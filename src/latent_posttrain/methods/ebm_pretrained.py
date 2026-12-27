from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.ebm import _CrossAttnBlock


class _LoRALinear(nn.Module):
    """Lightweight frozen-base + low-rank adapter linear layer (zero-init B)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(
            torch.empty(rank, base.in_features, dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=base.weight.dtype, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return out + delta


def _inject_lora(
    module: nn.Module,
    *,
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 16,
    alpha: float = 32.0,
) -> int:
    """Freeze `module` and wrap target Linear submodules with `_LoRALinear`."""
    for p in module.parameters():
        p.requires_grad_(False)
    replaced = 0
    for parent in module.modules():
        for name in targets:
            child = getattr(parent, name, None)
            if isinstance(child, nn.Linear):
                setattr(parent, name, _LoRALinear(child, rank=rank, alpha=alpha))
                replaced += 1
    return replaced


class PretrainedEnergyModule(nn.Module):
    """Pretrained-initialized Energy-Based Latent Descent module on a frozen LLM backbone.

    Key innovations over randomly-initialized EBM:
    1. Clones `num_ctx_layers` Transformer blocks directly from the pretrained LLM's Coda
       so the context encoder inherits full pretrained English, math, RoPE, and arithmetic
       circuits from Step 0 (while keeping the LLM backbone itself 100% frozen).
    2. Defines a coercive, zero-init-identity scalar energy function:
           E(ctx, u) = (1 / 2D) ||u - mu(ctx)||^2 + gamma * E_xattn(ctx_mem, ctx_pool, u)
       where `mu(ctx) = u0 + delta_zero_init(ctx_last)` and `E_xattn` is a zero-init
       cross-attention residual energy. At initialization, grad_u E(ctx, u0) == 0 exactly
       for every K >= 0 (strict zero-init identity).
    3. At test time, runs pure constrained gradient descent on E(ctx, u) in normalized
       coordinates `u = h / h_rms_scale` with dimension-invariant gradient scaling
       `-D * grad_u E`, ensuring monotone convergence across K = 1..32 without overshoot.
    """

    def __init__(
        self,
        backbone: SplitBackbone,
        cfg: MethodConfig,
        *,
        num_ctx_layers: int = 4,
        xattn_gamma: float = 1.0,
        use_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.hidden_size = backbone.hidden_size
        self.is_tiny = backbone.is_tiny
        self.default_steps = cfg.steps
        self.step_size = cfg.ebm_step_size
        self.epsilon = cfg.ebm_epsilon
        self.margin = cfg.ebm_margin
        self.xattn_gamma = xattn_gamma
        self.use_lora = use_lora

        # Clone pretrained Coda layers (keep their native dtype for fast SDPA on ROCm).
        n_avail = len(backbone.coda)
        n_use = min(max(1, num_ctx_layers), n_avail)
        self.ctx_layers = nn.ModuleList(
            [copy.deepcopy(backbone.coda[i]) for i in range(n_use)]
        )
        self.ctx_norm = copy.deepcopy(backbone.final_norm)
        if use_lora and not backbone.is_tiny:
            _inject_lora(self.ctx_layers, rank=lora_rank, alpha=lora_alpha)
            for p in self.ctx_norm.parameters():
                p.requires_grad_(True)
        else:
            for p in list(self.ctx_layers.parameters()) + list(self.ctx_norm.parameters()):
                p.requires_grad_(True)

        # Compact fp32 energy head parameters.
        self.register_buffer("h_rms_scale", torch.ones(()))

        d_ebm = min(cfg.ebm_d_model, self.hidden_size)
        n_heads = cfg.ebm_num_heads
        while n_heads > 1 and d_ebm % n_heads != 0:
            n_heads -= 1
        self.d_ebm = d_ebm
        drop = cfg.ebm_dropout

        # Zero-init latent displacement for coercive energy center mu(ctx) = u0 + delta(ctx).
        self.mu_proj = nn.Sequential(
            nn.RMSNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        with torch.no_grad():
            self.mu_proj[-1].weight.zero_()
            self.mu_proj[-1].bias.zero_()

        # Nonlinear cross-attention residual energy E_xattn(ctx_mem, ctx_pool, u).
        self.ctx_to_ebm = nn.Linear(self.hidden_size, d_ebm)
        self.ctx_pool_proj = nn.Sequential(
            nn.RMSNorm(d_ebm * 2),
            nn.Linear(d_ebm * 2, d_ebm),
            nn.SiLU(),
        )
        self.h_in = nn.Linear(self.hidden_size, d_ebm)
        self.score_blocks = nn.ModuleList(
            [
                _CrossAttnBlock(d_ebm, n_heads, dropout=drop)
                for _ in range(max(1, cfg.ebm_score_layers))
            ]
        )
        self.xattn_energy_head = nn.Sequential(
            nn.RMSNorm(d_ebm * 3),
            nn.Linear(d_ebm * 3, d_ebm),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_ebm, 1),
        )
        with torch.no_grad():
            self.xattn_energy_head[-1].weight.zero_()
            self.xattn_energy_head[-1].bias.zero_()

    def fp32_head_modules(self) -> list[nn.Module]:
        return [
            self.mu_proj,
            self.ctx_to_ebm,
            self.ctx_pool_proj,
            self.h_in,
            self.score_blocks,
            self.xattn_energy_head,
        ]

    def move_to_device(
        self, device: torch.device, ctx_dtype: torch.dtype | None = None
    ) -> PretrainedEnergyModule:
        """Place pretrained ctx_layers in `ctx_dtype` (e.g. bf16) and energy head in fp32."""
        self.to(device)
        if ctx_dtype is not None and not self.is_tiny:
            self.ctx_layers.to(dtype=ctx_dtype)
            self.ctx_norm.to(dtype=ctx_dtype)
        for mod in self.fp32_head_modules():
            mod.to(dtype=torch.float32)
        self.h_rms_scale = self.h_rms_scale.to(device=device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def set_latent_scale(self, h_ref: torch.Tensor) -> float:
        rms = h_ref.detach().float().pow(2).mean().sqrt().clamp(min=1e-4)
        self.h_rms_scale.fill_(float(rms.item()))
        return float(self.h_rms_scale.item())

    def encode_context(
        self,
        backbone: SplitBackbone,
        ctx_seq: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run pretrained cloned layers ONCE over `ctx_seq` -> cached context memory."""
        ctx_dtype = next(self.ctx_layers.parameters()).dtype
        h = ctx_seq.to(dtype=ctx_dtype)
        if self.is_tiny:
            for layer in self.ctx_layers:
                h = layer(h)
        else:
            kwargs = backbone._hf_layer_kwargs(h, attention_mask=ctx_mask)
            for layer in self.ctx_layers:
                out = layer(h, **kwargs)
                h = out[0] if isinstance(out, tuple) else out

        h_normed = self.ctx_norm(h).float()  # (B, S, D) in fp32
        scale = self.h_rms_scale.to(device=ctx_seq.device, dtype=torch.float32)

        # Energy center mu(ctx) = u0 + delta_zero_init(h_normed[:, -1])
        u0 = ctx_seq[:, -1, :].detach().float() / scale
        mu = u0 + self.mu_proj(h_normed[:, -1, :])  # (B, D)

        # Cross-attention memory & pooled summary in fp32.
        ctx_mem = self.ctx_to_ebm(h_normed)  # (B, S, d_ebm)
        last_tok = ctx_mem[:, -1, :]
        if ctx_mask is None:
            mean_tok = ctx_mem.mean(dim=1)
        else:
            m = ctx_mask.float().unsqueeze(-1)
            mean_tok = (ctx_mem * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        ctx_pool = self.ctx_pool_proj(torch.cat([last_tok, mean_tok], dim=-1))

        return {"mu": mu, "ctx_mem": ctx_mem, "ctx_pool": ctx_pool}

    def energy_from_mem(
        self,
        mem: dict[str, torch.Tensor],
        h: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scalar energy E(ctx, h) for `h` of shape `(B, D)` or `(B, M, D)`."""
        squeeze_m = h.ndim == 2
        h_3d = h.unsqueeze(1) if squeeze_m else h
        scale = self.h_rms_scale.to(device=h.device, dtype=torch.float32)
        u = h_3d.float() / scale  # (B, M, D)

        # 1. Coercive quadratic potential well: (1 / 2D) ||u - mu(ctx)||^2
        mu = mem["mu"].unsqueeze(1)  # (B, 1, D)
        e_quad = 0.5 * (u - mu).pow(2).mean(dim=-1)  # (B, M)

        # 2. Nonlinear cross-attention residual energy.
        if self.xattn_gamma != 0.0:
            q = self.h_in(u)
            ctx_mem = mem["ctx_mem"]
            for blk in self.score_blocks:
                q = blk(q, ctx_mem, ctx_mask=ctx_mask)
            pool_exp = mem["ctx_pool"].unsqueeze(1).expand_as(q)
            feat = torch.cat([q, pool_exp, q * pool_exp], dim=-1)
            e_xattn = self.xattn_energy_head(feat).squeeze(-1)  # (B, M)
            e = e_quad + self.xattn_gamma * e_xattn
        else:
            e = e_quad

        return e.squeeze(1) if squeeze_m else e

    def compute_dsm_loss(
        self,
        mem: dict[str, torch.Tensor],
        h0: torch.Tensor,
        h_pos: torch.Tensor,
        *,
        ctx_mask: torch.Tensor | None = None,
        noise_std: float = 0.15,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Denoising Score Matching: train `-D * grad_u E(ctx, u_t)` -> `u_pos - u_t`."""
        scale = self.h_rms_scale.to(device=h0.device, dtype=torch.float32)
        u0 = h0.detach().float() / scale
        u_pos = h_pos.detach().float() / scale

        bsz = u0.shape[0]
        t = torch.rand((bsz, 1), device=u0.device, dtype=torch.float32)
        anchor = torch.rand((bsz, 1), device=u0.device, dtype=torch.float32) < 0.2
        t = torch.where(anchor, torch.zeros_like(t), t)
        ns = torch.where(anchor, noise_std * 0.25, noise_std)
        u_t = ((1.0 - t) * u_pos + t * u0 + torch.randn_like(u_pos) * ns).detach().requires_grad_(
            True
        )

        e = self.energy_from_mem(mem, u_t * scale, ctx_mask=ctx_mask)
        (grad_u,) = torch.autograd.grad(e.sum(), u_t, create_graph=True)
        score = -float(self.hidden_size) * grad_u
        target = u_pos - u_t.detach()
        loss = F.mse_loss(score, target)
        cos = F.cosine_similarity(score.detach(), target.detach(), dim=-1).mean()
        return loss, {"ebm_dsm_loss": float(loss.detach()), "ebm_score_cos": float(cos)}

    def refine_from_mem(
        self,
        mem: dict[str, torch.Tensor],
        h0: torch.Tensor,
        *,
        steps: int,
        step_size: float | None = None,
        epsilon: float | None = None,
        relative_eps: bool = True,
        ctx_mask: torch.Tensor | None = None,
        create_graph: bool = False,
        grad_clip: float = 5.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run K steps of constrained latent gradient descent on E(ctx, u)."""
        if steps <= 0:
            return h0, {
                "ebm_steps": 0.0,
                "ebm_energy_start": 0.0,
                "ebm_energy_end": 0.0,
                "ebm_energy_drop": 0.0,
                "ebm_delta_norm": 0.0,
            }

        lr = self.step_size if step_size is None else step_size
        eps = self.epsilon if epsilon is None else epsilon
        scale = self.h_rms_scale.to(device=h0.device, dtype=torch.float32)

        h_anchor = h0.detach().float()
        u_anchor = h_anchor / scale
        u = u_anchor.clone()

        if relative_eps:
            max_u_norm = eps * u_anchor.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            max_u_norm = torch.full(
                (h0.shape[0], 1),
                float(eps) / float(scale.item()),
                device=h0.device,
                dtype=torch.float32,
            )

        mem_eff: dict[str, torch.Tensor] = (
            mem if create_graph else {k: v.detach() for k, v in mem.items()}
        )

        with torch.enable_grad():
            e_start = float(
                self.energy_from_mem(mem_eff, u * scale, ctx_mask=ctx_mask).mean().detach()
            )
            for _ in range(steps):
                u_var = u if create_graph else u.detach()
                if not u_var.requires_grad:
                    u_var = u_var.requires_grad_(True)
                e = self.energy_from_mem(mem_eff, u_var * scale, ctx_mask=ctx_mask)
                (grad_u,) = torch.autograd.grad(e.sum(), u_var, create_graph=create_graph)
                g = float(self.hidden_size) * grad_u
                if grad_clip > 0.0:
                    g_rms = (g.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                    g = g * torch.clamp(grad_clip / g_rms, max=1.0)
                u_next = u_var - lr * g
                delta_u = u_next - u_anchor
                delta_norm = (delta_u.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
                proj_scale = torch.clamp(max_u_norm / delta_norm, max=1.0)
                u = u_anchor + delta_u * proj_scale
            e_end = float(
                self.energy_from_mem(mem_eff, u * scale, ctx_mask=ctx_mask).mean().detach()
            )

        h_refined = (u * scale).to(h0.dtype)
        delta_h_norm = float((h_refined.float() - h0.float()).norm(dim=-1).mean().detach())
        return h_refined, {
            "ebm_steps": float(steps),
            "ebm_energy_start": e_start,
            "ebm_energy_end": e_end,
            "ebm_energy_drop": e_start - e_end,
            "ebm_delta_norm": delta_h_norm,
        }

    def parameter_groups(
        self, ctx_lr: float, head_lr: float, weight_decay: float = 0.01
    ) -> list[dict[str, Any]]:
        """Separate learning rates for trainable pretrained/LoRA ctx layers vs energy head."""
        ctx_params = [
            p
            for p in list(self.ctx_layers.parameters()) + list(self.ctx_norm.parameters())
            if p.requires_grad
        ]
        head_params = [
            p for mod in self.fp32_head_modules() for p in mod.parameters() if p.requires_grad
        ]
        return [
            {"params": ctx_params, "lr": ctx_lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]
