from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.methods.ebm_pretrained import _inject_lora


class LoRACodaBaseline(nn.Module):
    """B0 Competitor: Standard static LoRA adapter on the Coda (`T=1`, no latent reasoning)."""

    def __init__(
        self,
        backbone: SplitBackbone,
        *,
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.is_tiny = backbone.is_tiny
        self.coda = copy.deepcopy(backbone.coda)
        self.final_norm = copy.deepcopy(backbone.final_norm)
        if not backbone.is_tiny:
            _inject_lora(self.coda, rank=rank, alpha=alpha)
            for p in self.final_norm.parameters():
                p.requires_grad_(True)
        else:
            for p in list(self.coda.parameters()) + list(self.final_norm.parameters()):
                p.requires_grad_(True)

    def move_to_device(
        self, device: torch.device, dtype: torch.dtype | None = None
    ) -> LoRACodaBaseline:
        self.to(device)
        if dtype is not None and not self.is_tiny:
            self.coda.to(dtype=dtype)
            self.final_norm.to(dtype=dtype)
        return self

    def forward_logits(
        self,
        backbone: SplitBackbone,
        h_seq: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = next(self.coda.parameters()).dtype
        h = h_seq.to(dtype=dtype)
        if self.is_tiny:
            for layer in self.coda:
                h = layer(h)
        else:
            kwargs = backbone._hf_layer_kwargs(h, attention_mask=attention_mask)
            for layer in self.coda:
                out = layer(h, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
        h_last = self.final_norm(h[:, -1, :])
        return backbone.lm_head(h_last)


class PauseTokenCoda(nn.Module):
    """B1 Competitor: Pause Tokens / SPOT (Goyal et al. 2024 / 2025–2026).

    Appends `M` learnable continuous `<pause>` embeddings after `h_seq` and runs the
    LoRA-adapted Coda layers ONCE (`T=1`, extra horizontal compute, zero recurrence,
    zero scalar energy function).
    """

    def __init__(
        self,
        backbone: SplitBackbone,
        *,
        num_pause: int = 6,
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.hidden_size = backbone.hidden_size
        self.is_tiny = backbone.is_tiny
        self.num_pause = num_pause
        self.coda = copy.deepcopy(backbone.coda)
        self.final_norm = copy.deepcopy(backbone.final_norm)
        if not backbone.is_tiny:
            _inject_lora(self.coda, rank=rank, alpha=alpha)
            for p in self.final_norm.parameters():
                p.requires_grad_(True)
        else:
            for p in list(self.coda.parameters()) + list(self.final_norm.parameters()):
                p.requires_grad_(True)

        self.register_buffer("h_rms_scale", torch.ones(()))
        self.pause_tokens = nn.Parameter(torch.randn(1, num_pause, self.hidden_size) * 0.05)

    def move_to_device(
        self, device: torch.device, dtype: torch.dtype | None = None
    ) -> PauseTokenCoda:
        self.to(device)
        if dtype is not None and not self.is_tiny:
            self.coda.to(dtype=dtype)
            self.final_norm.to(dtype=dtype)
        self.pause_tokens.data = self.pause_tokens.data.to(device=device, dtype=torch.float32)
        self.h_rms_scale = self.h_rms_scale.to(device=device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def set_latent_scale(self, h_ref: torch.Tensor) -> float:
        rms = h_ref.detach().float().pow(2).mean().sqrt().clamp(min=1e-4)
        self.h_rms_scale.fill_(float(rms.item()))
        return float(self.h_rms_scale.item())

    def forward_logits(
        self,
        backbone: SplitBackbone,
        h_seq: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = next(self.coda.parameters()).dtype
        bsz = h_seq.shape[0]
        scale = self.h_rms_scale.to(device=h_seq.device, dtype=torch.float32)
        h0 = h_seq[:, -1:, :].detach().float()
        pause = (h0 + self.pause_tokens * scale).to(dtype=dtype)
        joint = torch.cat([h_seq.to(dtype=dtype), pause], dim=1)

        if self.is_tiny:
            h = joint
            for layer in self.coda:
                h = layer(h)
        else:
            if attention_mask is None:
                full_mask = None
            else:
                ones = torch.ones(
                    (bsz, self.num_pause), device=h_seq.device, dtype=attention_mask.dtype
                )
                full_mask = torch.cat([attention_mask, ones], dim=1)
            kwargs = backbone._hf_layer_kwargs(joint, attention_mask=full_mask)
            h = joint
            for layer in self.coda:
                out = layer(h, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
        h_last = self.final_norm(h[:, -1, :])
        return backbone.lm_head(h_last)


class LoopedTransformerCoda(nn.Module):
    """B2 Competitor: Depth-Recurrent / Looped Transformer (Huginn-style, Geiping et al. 2025).

    Loops `num_layers` weight-shared LoRA-adapted pretrained layers `T` times over
    `[ctx_seq, Z_{t-1}]` with residual injection `Z_t = RMSLock(Z_{t-1} + alpha * (Y_t - Z_{t-1}))`,
    WITHOUT any scalar energy function, equilibrium verification, or adaptive halting.
    Provides an exact ablation against `RecurrentLatentLogicEBM` to isolate the value of
    energy-guided gating & halting against blind fixed-T looping / overthinking.
    """

    def __init__(
        self,
        backbone: SplitBackbone,
        *,
        num_layers: int = 4,
        num_thoughts: int = 6,
        rank: int = 16,
        alpha: float = 32.0,
        damping: float = 0.5,
        learnable_damping: bool = False,
        use_verify_head: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = backbone.hidden_size
        self.is_tiny = backbone.is_tiny
        self.num_thoughts = num_thoughts
        self.damping = damping
        self.learnable_damping = learnable_damping
        self.use_verify_head = use_verify_head
        if learnable_damping:
            # Initialize sigmoid(0.0) == 0.50 (exact match to fixed damping=0.5!)
            self.damping_logit = nn.Parameter(torch.tensor(0.0))
        else:
            self.damping_logit = None
        if use_verify_head:
            self.verify_head: nn.Module | None = nn.Sequential(
                nn.RMSNorm(self.hidden_size * 2),
                nn.Linear(self.hidden_size * 2, self.hidden_size // 2),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(self.hidden_size // 2, 1),
            )
            nn.init.zeros_(self.verify_head[-1].weight)
            nn.init.constant_(self.verify_head[-1].bias, -2.0)
        else:
            self.verify_head = None

        n_avail = len(backbone.coda)
        n_use = min(max(1, num_layers), n_avail)
        self.loop_layers = nn.ModuleList(
            [copy.deepcopy(backbone.coda[i]) for i in range(n_use)]
        )
        for idx, layer in enumerate(self.loop_layers):
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "layer_idx"):
                attn.layer_idx = idx
        self.final_norm = copy.deepcopy(backbone.final_norm)
        if not backbone.is_tiny:
            _inject_lora(self.loop_layers, rank=rank, alpha=alpha)
            for p in self.final_norm.parameters():
                p.requires_grad_(True)
        else:
            for p in list(self.loop_layers.parameters()) + list(self.final_norm.parameters()):
                p.requires_grad_(True)

        self.register_buffer("h_rms_scale", torch.ones(()))
        self.slot_init = nn.Parameter(torch.randn(1, num_thoughts, self.hidden_size) * 0.05)

    def move_to_device(
        self, device: torch.device, dtype: torch.dtype | None = None
    ) -> LoopedTransformerCoda:
        self.to(device)
        if dtype is not None and not self.is_tiny:
            self.loop_layers.to(dtype=dtype)
            self.final_norm.to(dtype=dtype)
        self.slot_init.data = self.slot_init.data.to(device=device, dtype=torch.float32)
        self.h_rms_scale = self.h_rms_scale.to(device=device, dtype=torch.float32)
        if self.damping_logit is not None:
            self.damping_logit.data = self.damping_logit.data.to(device=device, dtype=torch.float32)
        if self.verify_head is not None:
            self.verify_head.to(device=device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def set_latent_scale(self, h_ref: torch.Tensor) -> float:
        rms = h_ref.detach().float().pow(2).mean().sqrt().clamp(min=1e-4)
        self.h_rms_scale.fill_(float(rms.item()))
        return float(self.h_rms_scale.item())

    def forward_logits_trajectory(
        self,
        backbone: SplitBackbone,
        h_seq: torch.Tensor,
        *,
        steps: int,
        attention_mask: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Run `steps` blind recurrent loops and return next-token logits at each step `1..T`."""
        dtype = next(self.loop_layers.parameters()).dtype
        bsz, ctx_len, _ = h_seq.shape
        scale = self.h_rms_scale.to(device=h_seq.device, dtype=torch.float32)
        h0 = h_seq[:, -1, :].detach().float()
        z_t = h0.unsqueeze(1).expand(bsz, self.num_thoughts, -1) + self.slot_init * scale
        target_rms = h0.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4).unsqueeze(1)

        logits_per_step: list[torch.Tensor] = []
        fp_e_list: list[torch.Tensor] = []
        ver_l_list: list[torch.Tensor] = []
        h_ctx = h_seq.to(dtype=dtype)

        # Prefix KV-cache reuse for HF models: prefill ctx ONCE instead of T times (5x-13x faster!)
        prefix_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        kw_z: dict[str, Any] = {}
        if not self.is_tiny:
            from transformers.cache_utils import DynamicCache

            device = h_seq.device
            total_len = ctx_len + self.num_thoughts
            ctx_m = (
                torch.ones((bsz, ctx_len), device=device, dtype=torch.long)
                if attention_mask is None
                else attention_mask.to(device=device, dtype=torch.long)
            )
            full_m = torch.cat(
                [ctx_m, torch.ones((bsz, self.num_thoughts), device=device, dtype=torch.long)],
                dim=1,
            )
            pos_all = (full_m.cumsum(dim=-1) - 1).clamp(min=0)
            pos_ctx, pos_z = pos_all[:, :ctx_len], pos_all[:, ctx_len:]
            min_val = torch.finfo(dtype).min

            c_ctx = torch.triu(
                torch.ones(ctx_len, ctx_len, device=device, dtype=torch.bool), diagonal=1
            )
            kp_ctx = (ctx_m == 0).unsqueeze(1).unsqueeze(2)
            eye_ctx = torch.eye(ctx_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
            blk_ctx = (c_ctx.unsqueeze(0).unsqueeze(0) | kp_ctx) & ~eye_ctx
            attn_ctx = torch.zeros((bsz, 1, ctx_len, ctx_len), device=device, dtype=dtype)
            attn_ctx = attn_ctx.masked_fill(blk_ctx, min_val)
            kw_ctx: dict[str, Any] = {"position_ids": pos_ctx, "attention_mask": attn_ctx}
            if backbone.rotary_emb is not None:
                kw_ctx["position_embeddings"] = backbone.rotary_emb(h_ctx, pos_ctx)

            kv_cache = DynamicCache()
            h_c = h_ctx
            for layer in self.loop_layers:
                out = layer(h_c, **kw_ctx, cache=kv_cache, use_cache=True)
                h_c = out[0] if isinstance(out, tuple) else out
            prefix_kv = [
                (kv_cache.layers[li].keys, kv_cache.layers[li].values)
                for li in range(len(self.loop_layers))
            ]

            # Causal mask for M thought slots attending to [ctx_seq (padded), Z_t (causal)]
            c_z = torch.triu(
                torch.ones(self.num_thoughts, self.num_thoughts, device=device, dtype=torch.bool),
                diagonal=1,
            )
            causal_z = torch.zeros(
                (self.num_thoughts, total_len), device=device, dtype=torch.bool
            )
            causal_z[:, ctx_len:] = c_z
            kp_full = (full_m == 0).unsqueeze(1).unsqueeze(2)
            attn_z = torch.zeros((bsz, 1, self.num_thoughts, total_len), device=device, dtype=dtype)
            attn_z = attn_z.masked_fill(causal_z.unsqueeze(0).unsqueeze(0) | kp_full, min_val)
            dummy_z = h_c[:, :1, :].expand(bsz, self.num_thoughts, -1)
            kw_z = {"position_ids": pos_z, "attention_mask": attn_z}
            if backbone.rotary_emb is not None:
                kw_z["position_embeddings"] = backbone.rotary_emb(dummy_z, pos_z)

        for _ in range(steps):
            if self.is_tiny:
                joint = torch.cat([h_ctx, z_t.to(dtype=dtype)], dim=1)
                h = joint
                for layer in self.loop_layers:
                    h = layer(h)
                y_t = h[:, ctx_len:, :].float()
            else:
                from transformers.cache_utils import DynamicCache

                assert prefix_kv is not None
                step_cache = DynamicCache()
                for li, (k_pre, v_pre) in enumerate(prefix_kv):
                    step_cache.update(k_pre, v_pre, li)
                h_z = z_t.to(dtype=dtype)
                for layer in self.loop_layers:
                    out = layer(h_z, **kw_z, cache=step_cache, use_cache=True)
                    h_z = out[0] if isinstance(out, tuple) else out
                y_t = h_z.float()
            eff_damp = (
                torch.sigmoid(self.damping_logit)
                if self.damping_logit is not None
                else self.damping
            )
            z_prev = z_t
            z_next = (1.0 - eff_damp) * z_t + eff_damp * y_t
            z_rms = (z_next.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
            z_t = z_next * (target_rms / z_rms)
            fp_e = 0.5 * ((z_t - z_prev) / scale).pow(2).mean(dim=(-1, -2))
            fp_e_list.append(fp_e)
            if self.verify_head is not None:
                u_now = z_t / scale
                vf = torch.cat([u_now[:, -1, :], u_now.mean(dim=1)], dim=-1)
                ver_l_list.append(self.verify_head(vf).squeeze(-1))
            h_last = self.final_norm(z_t[:, -1, :].to(dtype=dtype))
            logits_per_step.append(backbone.lm_head(h_last))

        self._last_fp_energies = torch.stack(fp_e_list, dim=1)
        self._last_verify_logits = (
            torch.stack(ver_l_list, dim=1) if ver_l_list else None
        )
        return logits_per_step
