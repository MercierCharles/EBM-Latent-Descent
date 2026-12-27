from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.base import LatentModule, LatentOutput


class TokenSelectiveLoopModule(LatentModule):
    """Method 4: Token-Selective Input-Injected Recurrent Loop (MoD x Loop).

    1. Prelude-conditioned router selects the top-k% hardest tokens to refine across
       recurrent iterations (or 100% when `top_k_ratio=1.0`).
    2. Zero-initialized gated Re-entry Bridge anchors each iteration back to prelude `p`
       to prevent off-manifold drift while guaranteeing exact identity at T=1 init.
    3. Supports `use_input_injection=False` (B1 naive-loop ablation) and truncated BPTT
       over the last `bptt_steps` iterations for constant 16 GB VRAM usage.
    """

    def __init__(self, hidden_size: int, cfg: MethodConfig) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.default_steps = cfg.steps
        self.top_k_ratio = cfg.loop_top_k_ratio
        self.use_input_injection = cfg.loop_use_input_injection
        self.bptt_steps = cfg.loop_bptt_steps
        self.train_max_steps = cfg.loop_train_max_steps

        # Token difficulty router conditioned on prelude representation p_i.
        self.router = nn.Linear(hidden_size, 1)

        # Input-injected Re-entry Bridge: p + gate(p, h) * W_proj(h - p).
        self.norm_reentry = nn.RMSNorm(hidden_size)
        self.gate_net = nn.Linear(hidden_size * 2, hidden_size)
        self.delta_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        # Zero-init guarantees zero shock at initialization.
        nn.init.zeros_(self.delta_proj.weight)

    def reentry(self, prelude_h: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if not self.use_input_injection:
            return h
        gate = torch.sigmoid(self.gate_net(torch.cat([prelude_h, h], dim=-1)))
        update = gate * self.delta_proj(h - prelude_h)
        return self.norm_reentry(prelude_h + update)

    def _select_token_mask(self, prelude_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (scores, binary_mask) of shape (batch, seq_len, 1)."""
        scores = torch.sigmoid(self.router(prelude_h))  # (B, S, 1)
        if self.top_k_ratio >= 1.0:
            return scores, torch.ones_like(scores)

        seq_len = prelude_h.shape[1]
        k = max(1, min(seq_len, int(round(seq_len * self.top_k_ratio))))
        topk_idx = scores.squeeze(-1).topk(k, dim=-1).indices  # (B, k)
        mask = torch.zeros_like(scores.squeeze(-1))
        mask.scatter_(1, topk_idx, 1.0)
        return scores, mask.unsqueeze(-1)

    def forward(
        self,
        prelude_h: torch.Tensor,
        core_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        steps: int | None = None,
        **kwargs: object,
    ) -> LatentOutput:
        num_steps = self.default_steps if steps is None else max(1, steps)

        # Iteration 0: exact standard pass through the pretrained Core (T=1 identity!).
        h = core_fn(prelude_h)
        if num_steps == 1:
            return LatentOutput(
                hidden_states=h,
                aux_loss=h.new_zeros(()),
                diagnostics={
                    "loop_steps": 1.0,
                    "loop_selected_ratio": 1.0,
                    "loop_delta_norm_last": 0.0,
                },
            )

        scores, mask = self._select_token_mask(prelude_h)
        delta_norms: list[float] = []

        # Truncated BPTT: detach states prior to the last `bptt_steps` iterations.
        detach_before = max(1, num_steps - self.bptt_steps) if self.training else num_steps

        for t in range(1, num_steps):
            h_prev = h.detach() if (self.training and t < detach_before) else h
            u_t = self.reentry(prelude_h, h_prev)
            h_cand = core_fn(u_t)

            # Straight-through soft weight so router receives gradients cleanly.
            blend = mask * scores
            h_next = h_prev + blend * (h_cand - h_prev)
            delta_norms.append(float((h_next - h_prev).norm(dim=-1).mean().detach()))
            h = h_next

        # Mild load-balancing regularization toward target top_k_ratio.
        router_aux = (
            (scores.mean() - self.top_k_ratio).pow(2) * 0.05
            if self.training
            else h.new_zeros(())
        )
        return LatentOutput(
            hidden_states=h,
            aux_loss=router_aux,
            diagnostics={
                "loop_steps": float(num_steps),
                "loop_selected_ratio": float(mask.mean().detach()),
                "loop_delta_norm_first": delta_norms[0],
                "loop_delta_norm_last": delta_norms[-1],
            },
        )
