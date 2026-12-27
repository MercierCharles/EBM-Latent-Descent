from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.base import LatentModule, LatentOutput


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for scalar flow time t in [0, 1], shape (batch, dim)."""
    half = dim // 2
    idx = torch.arange(half, device=t.device, dtype=torch.float32)
    freqs = torch.exp(-math.log(10_000.0) * idx / max(half, 1))
    angles = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(t.dtype)


class LatentFlowMatchingModule(LatentModule):
    """Method 2: Latent Flow Matching ('Thought Denoiser').

    Learns a Rectified Flow velocity field v_theta(z_t, t, p) conditioned on the
    prelude representation `p` to transport noisy/initial latent states toward
    post-reasoning target hidden states (e.g., distilled from full-CoT or a teacher).
    Zero-initialized output gate `alpha` guarantees exact identity at initialization.
    """

    def __init__(self, hidden_size: int, cfg: MethodConfig) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.default_steps = cfg.steps
        self.noise_std = cfg.flow_noise_std
        inner = hidden_size * cfg.flow_hidden_mult

        self.norm_z = nn.RMSNorm(hidden_size)
        self.norm_p = nn.RMSNorm(hidden_size)
        self.time_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.velocity_net = nn.Sequential(
            nn.Linear(hidden_size * 2, inner),
            nn.SiLU(),
            nn.Linear(inner, hidden_size),
        )
        # Zero-init residual scale preserves pretrained backbone at step 0.
        self.alpha = nn.Parameter(torch.zeros(1))

    def predict_velocity(
        self, z_t: torch.Tensor, t: torch.Tensor, prelude_h: torch.Tensor
    ) -> torch.Tensor:
        t_emb = self.time_proj(_sinusoidal_time_embedding(t, self.hidden_size))
        z_cond = self.norm_z(z_t) + t_emb.unsqueeze(1)
        feat = torch.cat([z_cond, self.norm_p(prelude_h)], dim=-1)
        return self.velocity_net(feat)

    def compute_flow_loss(
        self,
        prelude_h: torch.Tensor,
        h0: torch.Tensor,
        z_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        batch = h0.shape[0]
        t = torch.rand(batch, device=h0.device, dtype=h0.dtype)
        z0 = h0.detach() + self.noise_std * torch.randn_like(h0)
        t_view = t.view(batch, 1, 1)
        z_t = (1.0 - t_view) * z0 + t_view * z_target.detach()
        v_target = z_target.detach() - z0
        v_pred = self.predict_velocity(z_t, t, prelude_h.detach())
        loss = F.mse_loss(v_pred, v_target)
        return loss, {
            "flow_mse": float(loss.detach()),
            "flow_alpha": float(self.alpha.detach().item()),
        }

    def integrate(
        self, prelude_h: torch.Tensor, h0: torch.Tensor, *, steps: int
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Euler ODE integration from t=0 to t=1 in N steps."""
        if steps <= 0:
            return h0, {"flow_steps": 0.0, "flow_alpha": float(self.alpha.detach().item())}

        batch = h0.shape[0]
        z = h0
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((batch,), i * dt, device=h0.device, dtype=h0.dtype)
            v = self.predict_velocity(z, t, prelude_h)
            z = z + dt * v
        refined = h0 + self.alpha * (z - h0)
        delta_norm = float((refined - h0).norm(dim=-1).mean().detach())
        return refined, {
            "flow_steps": float(steps),
            "flow_alpha": float(self.alpha.detach().item()),
            "flow_delta_norm": delta_norm,
        }

    def forward(
        self,
        prelude_h: torch.Tensor,
        core_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        steps: int | None = None,
        z_target: torch.Tensor | None = None,
        **kwargs: object,
    ) -> LatentOutput:
        h0 = core_fn(prelude_h)
        n_steps = self.default_steps if steps is None else steps
        refined, diag = self.integrate(prelude_h, h0, steps=n_steps)

        if self.training:
            target = z_target if isinstance(z_target, torch.Tensor) else h0
            aux_loss, flow_diag = self.compute_flow_loss(prelude_h, h0, target)
            diag.update(flow_diag)
        else:
            aux_loss = h0.new_zeros(())

        return LatentOutput(hidden_states=refined, aux_loss=aux_loss, diagnostics=diag)
