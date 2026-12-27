"""LEGACY (Phase-1 exploration): Early DSM/CD latent energy module.

Kept for reproducibility of Phase-1 ablations (`multihop` 37% ceiling). As verified by
our diagnostics and mathematical review, the DSM objective `||-D grad E - (u_pos - u_t)||^2`
has a unimodal quadratic global optimum `0.5 * mean((u - u_pos)^2)` and does not define a
normalized density. Use `ebm_multimodal.py` (Latent PoE constraint operators) or
`ebm_recurrent_logic.py` for active work.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.base import LatentModule, LatentOutput


class _SelfAttnBlock(nn.Module):
    """Pre-RMSNorm bidirectional self-attention block with explicit math attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            # mask: (B, T) with True/1 = valid, False/0 = pad
            key_pad = ~mask.bool()
            scores = scores.masked_fill(key_pad[:, None, None, :], -1e9)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.drop(self.out_proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


class _CrossAttnBlock(nn.Module):
    """Pre-RMSNorm cross-attention block (explicit math attn for exact 2nd-order autograd)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm_q = nn.RMSNorm(d_model)
        self.norm_kv = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_in: torch.Tensor,
        mem: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_cand, dim = q_in.shape
        t_ctx = mem.shape[1]
        q = self.q_proj(self.norm_q(q_in)).view(bsz, n_cand, self.num_heads, self.head_dim)
        kv = self.kv_proj(self.norm_kv(mem)).view(bsz, t_ctx, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, M, Dh)
        k = k.transpose(1, 2)  # (B, H, T, Dh)
        v = v.transpose(1, 2)

        # Broadcast multiply-sum avoids ROCm 2.14 nightly's bmm_outer_product Triton bug
        # during 2nd-order autograd (create_graph=True) when n_cand == 1.
        scores = (q.unsqueeze(3) * k.unsqueeze(2)).sum(dim=-1) / math.sqrt(self.head_dim)
        if ctx_mask is not None:
            key_pad = ~ctx_mask.bool()
            scores = scores.masked_fill(key_pad[:, None, None, :], -1e9)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = (attn.unsqueeze(-1) * v.unsqueeze(2)).sum(dim=3)
        out = out.transpose(1, 2).contiguous().view(bsz, n_cand, dim)
        x = q_in + self.drop(self.out_proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


def _sinusoidal_pos_emb(
    positions: torch.Tensor,
    dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute sinusoidal positional embeddings for integer positions of shape `(B, T)`."""
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=positions.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(half - 1, 1))
    )
    angles = positions.float().unsqueeze(-1) * freqs.view(1, 1, -1)
    emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb.to(dtype)


class EnergyBasedLatentModule(LatentModule):
    """Method 1: Energy-Based Latent Descent on a frozen LLM backbone.

    Supports both:
    - Token-wise scalar energy `E(p, h)` (compatible with standard Prelude->Core->Coda loop)
    - Context-conditioned Cross-Attention scalar energy `E(ctx_seq, h)` where candidate
      bottleneck states `h` cross-attend over the full prompt sequence `ctx_seq`, with
      dimension-invariant normalized coordinates `u = h / h_rms_scale` for smooth latent
      gradient descent, Contrastive Divergence, and Denoising Score Matching.
    """

    def __init__(self, hidden_size: int, cfg: MethodConfig) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.default_steps = cfg.steps
        self.step_size = cfg.ebm_step_size
        self.epsilon = cfg.ebm_epsilon
        self.margin = cfg.ebm_margin
        self.use_cross_attn = cfg.ebm_use_cross_attn

        # Token-wise fallback energy head (used by forward() and last_token_only mode).
        inner = hidden_size * cfg.ebm_hidden_mult
        self.norm_p = nn.RMSNorm(hidden_size)
        self.norm_h = nn.RMSNorm(hidden_size)
        self.energy_net = nn.Sequential(
            nn.Linear(hidden_size * 2, inner),
            nn.SiLU(),
            nn.Linear(inner, inner // 2),
            nn.SiLU(),
            nn.Linear(inner // 2, 1),
        )

        # Latent RMS scale buffer so coordinates u = h / h_rms_scale are O(1) across layers/models.
        self.register_buffer("h_rms_scale", torch.ones(()))

        # Full-context Cross-Attention EBM head.
        d_ebm = min(cfg.ebm_d_model, hidden_size)
        # Ensure num_heads divides d_ebm cleanly.
        n_heads = cfg.ebm_num_heads
        while n_heads > 1 and d_ebm % n_heads != 0:
            n_heads -= 1
        self.d_ebm = d_ebm
        drop = cfg.ebm_dropout
        self.ctx_in = nn.Linear(hidden_size, d_ebm)
        self.ctx_pos_scale = nn.Parameter(torch.tensor(0.1))
        self.ctx_blocks = nn.ModuleList(
            [
                _SelfAttnBlock(d_ebm, n_heads, dropout=drop)
                for _ in range(max(1, cfg.ebm_ctx_layers))
            ]
        )
        self.ctx_pool_proj = nn.Sequential(
            nn.RMSNorm(d_ebm * 2),
            nn.Linear(d_ebm * 2, d_ebm),
            nn.SiLU(),
        )
        self.h_in = nn.Linear(hidden_size, d_ebm)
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
            nn.Linear(d_ebm, d_ebm // 2),
            nn.SiLU(),
            nn.Linear(d_ebm // 2, 1),
        )

    @torch.no_grad()
    def set_latent_scale(self, h_ref: torch.Tensor) -> float:
        """Calibrate `h_rms_scale` from representative hidden states."""
        rms = h_ref.detach().float().pow(2).mean().sqrt().clamp(min=1e-4)
        self.h_rms_scale.fill_(float(rms.item()))
        return float(self.h_rms_scale.item())

    # ------------------------------------------------------------------
    # Full-context Cross-Attention EBM API
    # ------------------------------------------------------------------

    def encode_context(
        self,
        ctx_seq: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode prompt context sequence `(B, T, D)` ONCE before multi-step descent."""
        param_dtype = self.ctx_in.weight.dtype
        scale = self.h_rms_scale.to(dtype=param_dtype, device=ctx_seq.device)
        x = self.ctx_in(ctx_seq.to(param_dtype) / scale)
        bsz, seq_len, _ = x.shape
        if ctx_mask is None:
            pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
        else:
            pos = (ctx_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        x = x + self.ctx_pos_scale * _sinusoidal_pos_emb(pos, self.d_ebm, x.dtype)
        for blk in self.ctx_blocks:
            x = blk(x, mask=ctx_mask)

        # Last valid token (index -1 for left-padded sequences) + masked mean pooling.
        last_tok = x[:, -1, :]
        if ctx_mask is None:
            mean_tok = x.mean(dim=1)
        else:
            m = ctx_mask.to(dtype=x.dtype).unsqueeze(-1)
            mean_tok = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        ctx_pool = self.ctx_pool_proj(torch.cat([last_tok, mean_tok], dim=-1))
        return x, ctx_pool

    def energy_from_mem(
        self,
        ctx_mem: torch.Tensor,
        ctx_pool: torch.Tensor,
        h: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scalar energy `E(ctx, h)` for `h` of shape `(B, D)` or `(B, M, D)`.

        Returns `(B,)` for 2D `h` or `(B, M)` for 3D `h`.
        """
        squeeze_m = h.ndim == 2
        h_3d = h.unsqueeze(1) if squeeze_m else h
        param_dtype = self.h_in.weight.dtype
        scale = self.h_rms_scale.to(dtype=param_dtype, device=h.device)
        u = h_3d.to(param_dtype) / scale

        q = self.h_in(u)
        for blk in self.score_blocks:
            q = blk(q, ctx_mem, ctx_mask=ctx_mask)

        pool_exp = ctx_pool.unsqueeze(1).expand_as(q)
        feat = torch.cat([q, pool_exp, q * pool_exp], dim=-1)
        e = self.xattn_energy_head(feat).squeeze(-1)
        # Mild coercive quadratic anchor so E -> +inf as ||u|| -> inf.
        e = e + 1e-3 * u.pow(2).mean(dim=-1)
        return e.squeeze(1) if squeeze_m else e

    def compute_dsm_loss(
        self,
        ctx_mem: torch.Tensor,
        ctx_pool: torch.Tensor,
        h0: torch.Tensor,
        h_pos: torch.Tensor,
        *,
        ctx_mask: torch.Tensor | None = None,
        noise_std: float = 0.15,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Denoising / Trajectory Energy Score Matching along `h0 -> h_pos`.

        Trains the conservative vector field `-D * grad_u E(ctx, u * s)` to point toward
        `u_pos - u_t`, turning the scalar energy landscape into a smooth funnel around `h_pos`.
        """
        param_dtype = self.h_in.weight.dtype
        scale = self.h_rms_scale.to(dtype=param_dtype, device=h0.device)
        u0 = h0.detach().to(param_dtype) / scale
        u_pos = h_pos.detach().to(param_dtype) / scale

        bsz = u0.shape[0]
        # Sample along interpolation path from u_pos (t=0) to u0 (t=1), with 20% anchored
        # near u_pos (t=0) so grad_u E(ctx, u_pos) = 0 prevents overshoot at large K.
        t = torch.rand((bsz, 1), device=u0.device, dtype=param_dtype)
        anchor_mask = torch.rand((bsz, 1), device=u0.device, dtype=param_dtype) < 0.2
        t = torch.where(anchor_mask, torch.zeros_like(t), t)
        noise_scale = torch.where(anchor_mask, noise_std * 0.25, noise_std)
        noise = torch.randn_like(u_pos) * noise_scale
        u_t = ((1.0 - t) * u_pos + t * u0 + noise).detach().requires_grad_(True)

        e = self.energy_from_mem(ctx_mem, ctx_pool, u_t * scale, ctx_mask=ctx_mask)
        (grad_u,) = torch.autograd.grad(e.sum(), u_t, create_graph=True)
        # Scale gradient by hidden_size so -g_u matches O(1) coordinate displacement (u_pos - u_t).
        score = -float(self.hidden_size) * grad_u
        target = u_pos - u_t.detach()
        loss = F.mse_loss(score, target)
        cos = F.cosine_similarity(score.detach(), target.detach(), dim=-1).mean()
        return loss, {
            "ebm_dsm_loss": float(loss.detach()),
            "ebm_score_cos": float(cos),
        }

    def refine_from_mem(
        self,
        ctx_mem: torch.Tensor,
        ctx_pool: torch.Tensor,
        h0: torch.Tensor,
        *,
        steps: int,
        step_size: float | None = None,
        epsilon: float | None = None,
        relative_eps: bool = True,
        ctx_mask: torch.Tensor | None = None,
        create_graph: bool = False,
        grad_clip: float = 5.0,
        return_intermediate: bool = False,
    ) -> (
        tuple[torch.Tensor, dict[str, float]]
        | tuple[torch.Tensor, dict[str, float], torch.Tensor]
    ):
        """Run K steps of constrained latent gradient descent on `E(ctx, h)`.

        Uses dimension-invariant scaled step `u <- u - lr * (D * grad_u E)` and projects
        `h - h0` onto the L2 ball of radius `epsilon * ||h0||` (if `relative_eps=True`)
        or raw `epsilon` (if `relative_eps=False`).

        When `return_intermediate=True`, also returns a tensor of shape `(steps, B, D)`
        containing the latent state after each descent step (for process supervision).
        """
        if steps <= 0:
            diag = {
                "ebm_steps": 0.0,
                "ebm_energy_start": 0.0,
                "ebm_energy_end": 0.0,
                "ebm_energy_drop": 0.0,
                "ebm_delta_norm": 0.0,
            }
            if return_intermediate:
                return h0, diag, h0.new_zeros((0, *h0.shape))
            return h0, diag

        lr = self.step_size if step_size is None else step_size
        eps = self.epsilon if epsilon is None else epsilon
        param_dtype = self.h_in.weight.dtype
        scale = self.h_rms_scale.to(dtype=param_dtype, device=h0.device)

        h_anchor = h0.detach().to(param_dtype)
        u_anchor = h_anchor / scale
        u = u_anchor.clone()

        if relative_eps:
            max_u_norm = eps * u_anchor.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            max_u_norm = torch.full(
                (h0.shape[0], 1),
                float(eps) / float(scale.item()),
                device=h0.device,
                dtype=param_dtype,
            )

        ctx_m = ctx_mem if create_graph else ctx_mem.detach()
        ctx_p = ctx_pool if create_graph else ctx_pool.detach()
        last_g: torch.Tensor | None = None
        intermediate_us: list[torch.Tensor] = []

        with torch.enable_grad():
            e_start = float(
                self.energy_from_mem(ctx_m, ctx_p, u * scale, ctx_mask=ctx_mask)
                .mean()
                .detach()
            )
            for _ in range(steps):
                u_var = u if create_graph else u.detach()
                if not u_var.requires_grad:
                    u_var = u_var.requires_grad_(True)
                e = self.energy_from_mem(ctx_m, ctx_p, u_var * scale, ctx_mask=ctx_mask)
                (grad_u,) = torch.autograd.grad(
                    e.sum(), u_var, create_graph=create_graph
                )
                g = float(self.hidden_size) * grad_u
                if grad_clip > 0.0:
                    g_rms = g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
                    g = g * torch.clamp(grad_clip / g_rms, max=1.0)
                last_g = g
                u_next = u_var - lr * g
                delta_u = u_next - u_anchor
                delta_norm = delta_u.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                proj_scale = torch.clamp(max_u_norm / delta_norm, max=1.0)
                u = u_anchor + delta_u * proj_scale
                if return_intermediate:
                    intermediate_us.append(u)
            e_end = float(
                self.energy_from_mem(ctx_m, ctx_p, u * scale, ctx_mask=ctx_mask)
                .mean()
                .detach()
            )

        h_refined = (u * scale).to(h0.dtype)
        delta_h_norm = float((h_refined.float() - h0.float()).norm(dim=-1).mean().detach())
        final_grad_rms = (
            float(last_g.detach().pow(2).mean().sqrt()) if last_g is not None else 0.0
        )
        diag = {
            "ebm_steps": float(steps),
            "ebm_energy_start": e_start,
            "ebm_energy_end": e_end,
            "ebm_energy_drop": e_start - e_end,
            "ebm_delta_norm": delta_h_norm,
            "ebm_final_grad_rms": final_grad_rms,
        }
        if return_intermediate:
            # Stack intermediate states: (steps, B, D) in original h-space.
            h_intermediate = torch.stack(
                [(u_i * scale).to(h0.dtype) for u_i in intermediate_us], dim=0
            )
            return h_refined, diag, h_intermediate
        return h_refined, diag

    # ------------------------------------------------------------------
    # Legacy token-wise EBM API (backward-compatible with existing tests)
    # ------------------------------------------------------------------

    def energy(self, prelude_h: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Per-token scalar energy E(p, h) with shape (batch, seq_len)."""
        feat = torch.cat([self.norm_p(prelude_h), self.norm_h(h)], dim=-1)
        return self.energy_net(feat).squeeze(-1)

    def compute_contrastive_loss(
        self,
        prelude_h: torch.Tensor,
        h_pos: torch.Tensor,
        h_neg: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Margin + softplus contrastive energy objective: E(p, h+) < E(p, h-)."""
        e_pos = self.energy(prelude_h, h_pos).mean(dim=-1)
        e_neg = self.energy(prelude_h, h_neg).mean(dim=-1)
        # Soft margin pushes e_pos below e_neg by at least `self.margin`.
        loss = F.softplus(e_pos - e_neg + self.margin).mean()
        # Small L2 energy regularization keeps scores bounded.
        reg = 1e-3 * (e_pos.pow(2).mean() + e_neg.pow(2).mean())
        return loss + reg, {
            "ebm_e_pos": float(e_pos.mean().detach()),
            "ebm_e_neg": float(e_neg.mean().detach()),
            "ebm_gap": float((e_neg - e_pos).mean().detach()),
        }

    def refine(
        self,
        prelude_h: torch.Tensor,
        h0: torch.Tensor,
        *,
        steps: int,
        step_size: float | None = None,
        epsilon: float | None = None,
        last_token_only: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run K steps of constrained gradient descent on h to minimize E(p, h).

        When `last_token_only=True`, only the decision bottleneck `h[:, -1:, :]` is
        refined while keeping the prompt prefix untouched and strictly on-manifold.
        """
        if steps <= 0:
            return h0, {"ebm_steps": 0.0, "ebm_energy_drop": 0.0, "ebm_delta_norm": 0.0}

        lr = self.step_size if step_size is None else step_size
        eps = self.epsilon if epsilon is None else epsilon

        if last_token_only and h0.ndim == 3 and h0.shape[1] > 1:
            p_slice = prelude_h[:, -1:, :].detach()
            h_anchor = h0[:, -1:, :].detach()
        else:
            p_slice = prelude_h.detach()
            h_anchor = h0.detach()

        h = h_anchor.clone()

        # Enable grad locally so latent descent works inside torch.no_grad() eval loops.
        with torch.enable_grad():
            e_start = float(self.energy(p_slice, h).mean().detach())
            for _ in range(steps):
                h_var = h.detach().requires_grad_(True)
                e = self.energy(p_slice, h_var).sum()
                (grad_h,) = torch.autograd.grad(e, h_var, create_graph=False)
                h = h_var.detach() - lr * grad_h.detach()
                # Project onto L2 ball around h0 to prevent off-manifold drift.
                delta = h - h_anchor
                norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                scale = torch.clamp(eps / norm, max=1.0)
                h = h_anchor + delta * scale
            e_end = float(self.energy(p_slice, h).mean().detach())

        delta_norm = float((h - h_anchor).norm(dim=-1).mean().detach())
        if last_token_only and h0.ndim == 3 and h0.shape[1] > 1:
            refined = torch.cat([h0[:, :-1, :], h.to(h0.dtype)], dim=1)
        else:
            refined = h.to(h0.dtype)

        return refined, {
            "ebm_steps": float(steps),
            "ebm_energy_start": e_start,
            "ebm_energy_end": e_end,
            "ebm_energy_drop": e_start - e_end,
            "ebm_delta_norm": delta_norm,
        }

    def forward(
        self,
        prelude_h: torch.Tensor,
        core_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        steps: int | None = None,
        h_neg: torch.Tensor | None = None,
        **kwargs: object,
    ) -> LatentOutput:
        h0 = core_fn(prelude_h)
        k = self.default_steps if steps is None else steps

        if self.training:
            # Train EBM contrastively against supplied or noise-corrupted negatives.
            neg = (
                h_neg.detach()
                if isinstance(h_neg, torch.Tensor)
                else (h0.detach() + 0.5 * torch.randn_like(h0))
            )
            aux_loss, diag = self.compute_contrastive_loss(prelude_h.detach(), h0.detach(), neg)
            diag["ebm_steps"] = 0.0
            return LatentOutput(hidden_states=h0, aux_loss=aux_loss, diagnostics=diag)

        refined, diag = self.refine(prelude_h, h0, steps=k)
        return LatentOutput(hidden_states=refined, aux_loss=h0.new_zeros(()), diagnostics=diag)
