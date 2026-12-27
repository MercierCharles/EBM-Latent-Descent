"""LEGACY (Phase-1 exploration): Multi-slot extension of `ebm.py` (38.09% multihop).

Kept only for Phase-1 reproducibility; not used in active Latent PoE / recurrent benchmarks.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn

from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.base import LatentOutput
from latent_posttrain.methods.ebm import (
    EnergyBasedLatentModule,
    _SelfAttnBlock,
)


class MultiSlotEnergyModule(EnergyBasedLatentModule):
    """Multi-token latent scratchpad EBM: refines M latent slots jointly.

    Instead of a single bottleneck vector h[:, -1], maintains M latent slots
    Z = (B, M, D) that communicate via self-attention and cross-attend to the
    prompt context. The scalar energy E(ctx, Z) aggregates per-slot energies
    plus a slot-interaction term. Gradient descent refines all slots jointly,
    then a learned attention pool aggregates them into a single vector for
    decoding through the frozen Coda.

    This gives the latent descent Mx the working memory of the M=1 bottleneck,
    enabling sequential multi-hop computation (one hop per slot).
    """

    def __init__(
        self,
        hidden_size: int,
        cfg: MethodConfig,
        num_slots: int = 4,
    ) -> None:
        super().__init__(hidden_size, cfg)
        self.num_slots = num_slots
        d_ebm = self.d_ebm
        n_heads = max(1, d_ebm // 64)

        # Learnable per-slot initialization embeddings (added to h0 projection).
        # Slot 0 is zero-init so init_slots(h0)[:, 0] == h0 exactly.
        self.slot_init = nn.Parameter(torch.randn(num_slots, hidden_size) * 0.02)
        with torch.no_grad():
            self.slot_init[0].zero_()

        # Slot self-attention blocks (slots communicate with each other).
        self.slot_self_attn = nn.ModuleList(
            [_SelfAttnBlock(d_ebm, n_heads, dropout=cfg.ebm_dropout) for _ in range(2)]
        )
        self.slot_in = nn.Linear(hidden_size, d_ebm)

        # Slot interaction energy head: scores pairwise slot compatibility.
        self.slot_pair_head = nn.Sequential(
            nn.RMSNorm(d_ebm * 2),
            nn.Linear(d_ebm * 2, d_ebm),
            nn.SiLU(),
            nn.Linear(d_ebm, 1),
        )

        # Attention pool: aggregate M slots -> single vector for Coda decode.
        # Zero-init the output projection so aggregate_slots = slot 0 at init (identity).
        self.pool_query = nn.Parameter(torch.randn(d_ebm) * 0.02)
        self.pool_proj = nn.Sequential(
            nn.RMSNorm(d_ebm),
            nn.Linear(d_ebm, hidden_size),
        )
        with torch.no_grad():
            self.pool_proj[1].weight.zero_()
            self.pool_proj[1].bias.zero_()

    def init_slots(self, h0: torch.Tensor) -> torch.Tensor:
        """Initialize M slots from h0: (B, D) -> (B, M, D).

        Slot 0 is anchored to h0; slots 1..M-1 are h0 + learned slot embeddings.
        """
        param_dtype = self.slot_in.weight.dtype
        h0_p = h0.to(param_dtype)
        slots = h0_p.unsqueeze(1) + self.slot_init.unsqueeze(0).to(param_dtype)
        return slots  # (B, M, D)

    def encode_slots(
        self,
        ctx_mem: torch.Tensor,
        ctx_pool: torch.Tensor,
        slots: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode slots through self-attention + cross-attention -> (B, M, d_ebm)."""
        param_dtype = self.slot_in.weight.dtype
        scale = self.h_rms_scale.to(dtype=param_dtype, device=slots.device)
        u = slots.to(param_dtype) / scale  # (B, M, D)
        q = self.slot_in(u)  # (B, M, d_ebm)

        # Slot self-attention (slots communicate).
        for blk in self.slot_self_attn:
            q = blk(q)

        # Cross-attend to context.
        for blk in self.score_blocks:
            q = blk(q, ctx_mem, ctx_mask=ctx_mask)

        return q  # (B, M, d_ebm)

    def energy_slots(
        self,
        ctx_mem: torch.Tensor,
        ctx_pool: torch.Tensor,
        slots: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scalar energy E(ctx, Z) for slots (B, M, D) -> (B,).

        Combines per-slot energies (via the parent cross-attn head) with a
        pairwise slot-interaction term that encourages slots to form a
        coherent reasoning chain.
        """
        bsz, m_slots, dim = slots.shape
        param_dtype = self.h_in.weight.dtype
        scale = self.h_rms_scale.to(dtype=param_dtype, device=slots.device)

        # Per-slot energy via parent cross-attention head.
        q = self.encode_slots(ctx_mem, ctx_pool, slots, ctx_mask=ctx_mask)
        pool_exp = ctx_pool.unsqueeze(1).expand_as(q)
        feat = torch.cat([q, pool_exp, q * pool_exp], dim=-1)
        e_per_slot = self.xattn_energy_head(feat).squeeze(-1)  # (B, M)

        # Pairwise slot interaction: adjacent slots should be compatible.
        q_i = q[:, :-1, :]  # (B, M-1, d_ebm)
        q_j = q[:, 1:, :]  # (B, M-1, d_ebm)
        pair_feat = torch.cat([q_i, q_j], dim=-1)
        e_pair = self.slot_pair_head(pair_feat).squeeze(-1)  # (B, M-1)

        # Coercive quadratic anchor in normalized space.
        u = slots.to(param_dtype) / scale
        e_anchor = 1e-3 * u.pow(2).mean(dim=(-1, -2))  # (B,)

        e_total = e_per_slot.sum(dim=1) + 0.1 * e_pair.sum(dim=1) + e_anchor
        return e_total  # (B,)

    def refine_slots(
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
        """Run K steps of gradient descent on E(ctx, Z) over all M slots.

        Returns the aggregated (B, D) vector for Coda decoding, diagnostics,
        and optionally the intermediate slot states.
        """
        if steps <= 0:
            slots = self.init_slots(h0)
            agg = self.aggregate_slots(ctx_mem, ctx_pool, slots, ctx_mask=ctx_mask)
            diag = {
                "ebm_steps": 0.0,
                "ebm_energy_start": 0.0,
                "ebm_energy_end": 0.0,
                "ebm_energy_drop": 0.0,
                "ebm_delta_norm": 0.0,
            }
            if return_intermediate:
                return agg, diag, slots.unsqueeze(0)
            return agg, diag

        lr = self.step_size if step_size is None else step_size
        eps = self.epsilon if epsilon is None else epsilon
        param_dtype = self.slot_in.weight.dtype
        scale = self.h_rms_scale.to(dtype=param_dtype, device=h0.device)

        slots_anchor = self.init_slots(h0).detach().to(param_dtype)
        u_anchor = slots_anchor / scale  # (B, M, D)
        u = u_anchor.clone()

        if relative_eps:
            max_u_norm = eps * u_anchor.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            max_u_norm = torch.full(
                (h0.shape[0], 1, 1),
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
                self.energy_slots(ctx_m, ctx_p, u * scale, ctx_mask=ctx_mask).mean().detach()
            )
            for _ in range(steps):
                u_var = u if create_graph else u.detach()
                if not u_var.requires_grad:
                    u_var = u_var.requires_grad_(True)
                e = self.energy_slots(ctx_m, ctx_p, u_var * scale, ctx_mask=ctx_mask)
                (grad_u,) = torch.autograd.grad(e.sum(), u_var, create_graph=create_graph)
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
                self.energy_slots(ctx_m, ctx_p, u * scale, ctx_mask=ctx_mask).mean().detach()
            )

        slots_refined = (u * scale).to(h0.dtype)  # (B, M, D)
        agg = self.aggregate_slots(ctx_m, ctx_p, slots_refined, ctx_mask=ctx_mask)

        delta_h_norm = float(
            (slots_refined.float() - slots_anchor.float()).norm(dim=-1).mean().detach()
        )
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
            h_intermediate = torch.stack(
                [(u_i * scale).to(h0.dtype) for u_i in intermediate_us], dim=0
            )
            return agg, diag, h_intermediate
        return agg, diag

    def aggregate_slots(
        self,
        ctx_mem: torch.Tensor,
        ctx_pool: torch.Tensor,
        slots: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate M slots (B, M, D) -> single vector (B, D) via attention pool."""
        param_dtype = self.pool_proj[1].weight.dtype
        scale = self.h_rms_scale.to(dtype=param_dtype, device=slots.device)
        u = slots.to(param_dtype) / scale
        q = self.slot_in(u)  # (B, M, d_ebm)

        # Attention pool with learned query.
        query = self.pool_query.view(1, 1, -1).expand(q.shape[0], 1, -1)
        scores = (query * q).sum(dim=-1, keepdim=True) / math.sqrt(q.shape[-1])
        attn = torch.softmax(scores, dim=1)  # (B, M, 1)
        pooled = (attn * q).sum(dim=1)  # (B, d_ebm)

        out = self.pool_proj(pooled)  # (B, D)
        # Residual: keep close to slot 0 (anchored to h0).
        out = out + slots[:, 0, :].to(param_dtype)
        return out.to(slots.dtype)

    def forward(
        self,
        prelude_h: torch.Tensor,
        core_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        steps: int | None = None,
        h_neg: torch.Tensor | None = None,
        **kwargs: object,
    ) -> LatentOutput:
        """Fallback forward (token-wise path, for compatibility with base pipeline)."""
        return super().forward(prelude_h, core_fn, steps=steps, h_neg=h_neg, **kwargs)
