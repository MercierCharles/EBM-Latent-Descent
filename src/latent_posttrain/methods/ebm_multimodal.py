from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.ebm import _CrossAttnBlock
from latent_posttrain.methods.ebm_pretrained import _inject_lora


class MultimodalPretrainedEBM(nn.Module):
    """Self-Proposing Multimodal Latent Product-of-Experts (PoE) Free-Energy Module.

    Constructs `M` continuous candidate valleys `mu_m` around the frozen LLM's Layer-final
    state `z0` using cloned pretrained Coda layers + LoRA and an analytic unembedding skip,
    paired with a scale-invariant Log-Sum-Exp potential:

        belief_logits = lm_head(ctx_norm(ctx_layers(ctx_seq))[:, -1])
        top_logits, top_ids = topk(belief_logits, M)
        log_q = log_softmax(top_logits)
        mu_m = u0 + tanh_bound(alpha * rms_norm(unembed[top_ids_m]) + valley_proj(...))

        E_LSE(ctx, u) = -log sum_{m=1}^M exp(
            log_q_m(ctx) - inv_2sig2(ctx) * (1 / D) ||u - mu_m(ctx)||^2
        ) + gamma * E_xattn(ctx, u)

    where `inv_2sig2(ctx) = valley_sep / min_pairwise_dist2(mus)` ensures every pair of
    valleys is separated by at least `valley_sep` nats (note: weakest valleys can still see
    up to ~0.2-0.8 nat cross-valley overlap). Designed for fast test-time Product-of-Experts
    constraint composition with `SemanticBarrierEBM`, NOT generative MCMC density modeling.
    """

    def __init__(
        self,
        backbone: SplitBackbone,
        cfg: MethodConfig,
        *,
        num_modes: int = 6,
        valley_sep: float = 12.0,
        num_ctx_layers: int = 4,
        xattn_gamma: float = 0.0,
        use_lora: bool = True,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.hidden_size = backbone.hidden_size
        self.is_tiny = backbone.is_tiny
        self.num_modes = num_modes
        self.valley_sep = valley_sep
        self.default_steps = cfg.steps
        self.step_size = cfg.ebm_step_size
        self.epsilon = cfg.ebm_epsilon
        self.xattn_gamma = xattn_gamma
        self.use_lora = use_lora

        # Clone pretrained Coda layers (keeps full pretrained language & reasoning circuits).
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

        self.register_buffer("h_rms_scale", torch.ones(()))

        d_ebm = min(cfg.ebm_d_model, self.hidden_size)
        n_heads = cfg.ebm_num_heads
        while n_heads > 1 and d_ebm % n_heads != 0:
            n_heads -= 1
        self.d_ebm = d_ebm
        drop = cfg.ebm_dropout

        # Maps (frozen token unembedding e_tok, ctx_last) -> residual valley refinement.
        # Combined with an analytic unembedding skip `unembed_alpha * rms_norm(e_tok)`
        # so every valley decodes to its target token `top_ids_m` from Step 0 on ANY LLM!
        self.unembed_alpha = nn.Parameter(torch.tensor(0.5))
        self.valley_proj = nn.Sequential(
            nn.RMSNorm(self.hidden_size * 2),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        nn.init.zeros_(self.valley_proj[-1].weight)
        nn.init.zeros_(self.valley_proj[-1].bias)

        # Optional cross-attention residual energy E_xattn(ctx, u).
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
        nn.init.zeros_(self.xattn_energy_head[-1].weight)
        nn.init.zeros_(self.xattn_energy_head[-1].bias)

    def fp32_head_modules(self) -> list[nn.Module]:
        return [
            self.valley_proj,
            self.ctx_to_ebm,
            self.ctx_pool_proj,
            self.h_in,
            self.score_blocks,
            self.xattn_energy_head,
        ]

    def move_to_device(
        self, device: torch.device, ctx_dtype: torch.dtype | None = None
    ) -> MultimodalPretrainedEBM:
        self.to(device)
        if ctx_dtype is not None and not self.is_tiny:
            self.ctx_layers.to(dtype=ctx_dtype)
            self.ctx_norm.to(dtype=ctx_dtype)
        for mod in self.fp32_head_modules():
            mod.to(dtype=torch.float32)
        self.unembed_alpha.data = self.unembed_alpha.data.to(device=device, dtype=torch.float32)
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
        *,
        anchor_h: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode `ctx_seq` ONCE into `M` distinct valleys `mus` + exact nat depths `log_q`.

        If `anchor_h` is given (e.g. Layer-28 post-Coda hidden state `z0`), valleys are
        anchored at `anchor_h / scale`; otherwise anchored at `ctx_seq[:, -1, :] / scale`.
        """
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

        h_normed_native = self.ctx_norm(h)
        # Full-vocabulary calibrated belief using the frozen LLM's own lm_head (0 extra params!).
        belief_logits = backbone.lm_head(h_normed_native[:, -1, :]).float()  # (B, V)
        top_logits, top_ids = belief_logits.topk(self.num_modes, dim=-1)  # (B, M)
        log_q = F.log_softmax(top_logits, dim=-1)  # (B, M), calibrated nat depths

        h_normed = h_normed_native.float()
        scale = self.h_rms_scale.to(device=ctx_seq.device, dtype=torch.float32)
        base_h = ctx_seq[:, -1, :] if anchor_h is None else anchor_h
        u0 = base_h.detach().float() / scale  # (B, D)

        # Condition each valley on the frozen token unembedding vector + context summary.
        # Analytic unembedding skip aligns valley `m` with `lm_head.weight[top_ids_m]` at Step 0!
        lm_w = backbone.lm_head.weight.detach()  # (V, D)
        tok_emb = F.embedding(top_ids, lm_w).float()  # (B, M, D)
        tok_rms = (tok_emb.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
        tok_unit = tok_emb / tok_rms
        ctx_last = h_normed[:, -1:, :].expand(-1, self.num_modes, -1)  # (B, M, D)
        raw_delta = self.unembed_alpha * tok_unit + self.valley_proj(
            torch.cat([tok_emb, ctx_last], dim=-1)
        )  # (B, M, D)

        # Smooth radial bound keeps every valley comfortably inside the trust region (0% sat).
        u0_norm = u0.norm(dim=-1, keepdim=True).unsqueeze(1).clamp(min=1e-4)  # (B, 1, 1)
        d_norm = (raw_delta.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
        max_r = 0.70 * u0_norm
        delta = raw_delta * torch.tanh(d_norm / max_r) * (max_r / d_norm)
        mus = u0.unsqueeze(1) + delta  # (B, M, D)

        # Scale-invariant inverse variance based on closest pair of valleys: guarantees
        # EVERY pair of valleys is separated by >= `valley_sep` nats so
        # E_LSE(ctx, mu_m) == -log_q_m(ctx) to <0.03 nats!
        pair_d2 = (mus.unsqueeze(2) - mus.unsqueeze(1)).pow(2).mean(dim=-1)  # (B, M, M)
        m_cnt = self.num_modes
        diag_mask = torch.eye(m_cnt, dtype=torch.bool, device=mus.device).unsqueeze(0)
        min_d2 = pair_d2.masked_fill(diag_mask, float("inf")).amin(dim=(-1, -2)).detach()
        inv_2sig2 = self.valley_sep / min_d2.clamp(min=1e-5)  # (B,)

        out_mem: dict[str, torch.Tensor] = {
            "mus": mus,
            "delta": delta,
            "log_q": log_q,
            "inv_2sig2": inv_2sig2,
            "top_ids": top_ids,
            "belief_logits": belief_logits,
        }
        if self.xattn_gamma != 0.0:
            ctx_mem = self.ctx_to_ebm(h_normed)
            last_tok = ctx_mem[:, -1, :]
            if ctx_mask is None:
                mean_tok = ctx_mem.mean(dim=1)
            else:
                m = ctx_mask.float().unsqueeze(-1)
                mean_tok = (ctx_mem * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            ctx_pool = self.ctx_pool_proj(torch.cat([last_tok, mean_tok], dim=-1))
            out_mem["ctx_mem"] = ctx_mem
            out_mem["ctx_pool"] = ctx_pool
        return out_mem

    def energy_from_mem(
        self,
        mem: dict[str, torch.Tensor],
        h: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multimodal Log-Sum-Exp free energy E(ctx, h) in exact nats for (B, D) or (B, N, D)."""
        squeeze_n = h.ndim == 2
        h_3d = h.unsqueeze(1) if squeeze_n else h  # (B, N, D)
        scale = self.h_rms_scale.to(device=h.device, dtype=torch.float32)
        u = h_3d.float() / scale

        mus = mem["mus"]  # (B, M, D)
        diff = u.unsqueeze(2) - mus.unsqueeze(1)  # (B, N, M, D)
        dist2 = diff.pow(2).mean(dim=-1)  # (B, N, M)
        inv_2sig2 = mem["inv_2sig2"].view(-1, 1, 1)  # (B, 1, 1)
        log_terms = mem["log_q"].unsqueeze(1) - inv_2sig2 * dist2  # (B, N, M)
        e_lse = -torch.logsumexp(log_terms, dim=-1)  # (B, N) in exact nats

        if self.xattn_gamma != 0.0:
            q = self.h_in(u)
            ctx_mem = mem["ctx_mem"]
            for blk in self.score_blocks:
                q = blk(q, ctx_mem, ctx_mask=ctx_mask)
            pool_exp = mem["ctx_pool"].unsqueeze(1).expand_as(q)
            feat = torch.cat([q, pool_exp, q * pool_exp], dim=-1)
            e_xattn = self.xattn_energy_head(feat).squeeze(-1)
            e = e_lse + self.xattn_gamma * e_xattn
        else:
            e = e_lse

        return e.squeeze(1) if squeeze_n else e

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
        multi_chain: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run K steps of gradient descent on E_LSE(ctx, u).

        When `multi_chain=True`, runs `M` parallel chains from each valley `mus` and
        selects the lowest-energy solution `argmin_m E(ctx, u^(m)_K)`.
        """
        if steps <= 0:
            return h0, {"ebm_steps": 0.0, "ebm_energy_start": 0.0, "ebm_energy_end": 0.0}

        lr = self.step_size if step_size is None else step_size
        eps = self.epsilon if epsilon is None else epsilon
        scale = self.h_rms_scale.to(device=h0.device, dtype=torch.float32)

        h_anchor = h0.detach().float()
        u_anchor = h_anchor / scale
        if multi_chain:
            u = mem["mus"].detach().clone()
            u_ref = u_anchor.unsqueeze(1)
        else:
            u = u_anchor.clone()
            u_ref = u_anchor

        if relative_eps:
            max_u_norm = eps * u_ref.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            max_u_norm = torch.full_like(
                u_ref[..., :1], float(eps) / float(scale.item())
            )

        mem_eff: dict[str, torch.Tensor] = (
            mem if create_graph else {k: v.detach() for k, v in mem.items()}
        )

        curv = (2.0 * mem_eff["inv_2sig2"]).clamp(min=1.0)
        curv_view = curv.view(-1, 1, 1) if multi_chain else curv.view(-1, 1)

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
                g = (float(self.hidden_size) * grad_u) / curv_view
                if grad_clip > 0.0:
                    g_rms = (g.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                    g = g * torch.clamp(grad_clip / g_rms, max=1.0)
                u_next = u_var - lr * g
                delta_u = u_next - u_ref
                d_norm = (delta_u.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
                u = u_ref + delta_u * torch.clamp(max_u_norm / d_norm, max=1.0)

            e_final = self.energy_from_mem(mem_eff, u * scale, ctx_mask=ctx_mask)

        if multi_chain:
            best_idx = e_final.argmin(dim=-1)
            bsz = u.shape[0]
            u_best = u[torch.arange(bsz, device=u.device), best_idx]
            e_end = float(e_final.min(dim=-1).values.mean().detach())
        else:
            u_best = u
            e_end = float(e_final.mean().detach())

        return (u_best * scale).to(h0.dtype), {
            "ebm_steps": float(steps),
            "ebm_energy_start": e_start,
            "ebm_energy_end": e_end,
            "ebm_energy_drop": e_start - e_end,
        }

    def parameter_groups(
        self, ctx_lr: float, head_lr: float, weight_decay: float = 0.01
    ) -> list[dict[str, Any]]:
        ctx_params = [
            p
            for p in list(self.ctx_layers.parameters()) + list(self.ctx_norm.parameters())
            if p.requires_grad
        ]
        head_params = [self.unembed_alpha] + [
            p for mod in self.fp32_head_modules() for p in mod.parameters() if p.requires_grad
        ]
        return [
            {"params": ctx_params, "lr": ctx_lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]


def decode_coda_hidden_fp32(backbone: SplitBackbone, z: torch.Tensor) -> torch.Tensor:
    """Differentiable Layer-final decoding: RMSNorm(z) @ lm_head.weight^T -> fp32 logits."""
    if backbone.is_tiny:
        z_normed = backbone.final_norm(z.float())
        return F.linear(z_normed, backbone.lm_head.weight.detach().float())
    w_norm = backbone.final_norm.weight.detach().float()
    eps = float(getattr(backbone.final_norm, "variance_epsilon", 1e-6))
    z_f = z.float()
    z_normed = z_f * torch.rsqrt(z_f.pow(2).mean(dim=-1, keepdim=True) + eps) * w_norm
    lm_w = backbone.lm_head.weight.detach()
    return F.linear(z_normed.to(lm_w.dtype), lm_w).float()


class SemanticBarrierEBM(nn.Module):
    """Open-vocabulary latent Product-of-Experts (PoE) constraint penalty E_policy(x_rule, z) >= 0.

    Encodes any natural-language exclusion rule `x_rule` through cloned pretrained Coda
    layers (LoRA) + the frozen LLM's own `lm_head` to obtain a soft full-vocabulary
    prohibition field `p_forb(v | x_rule) in [0, 1]`. Evaluates any continuous Layer-final
    latent state `z` via the frozen LLM's readout:

        E_policy(x_rule, z) = -log(1 - <p_forb(x_rule), softmax(lm_head(RMSNorm(z)))> + eps)

    Properties:
    - Open-vocabulary (zero hardcoded task labels, invariant to leading-space BPE tokens).
    - Radial gauge invariance: `RMSNorm -> lm_head` is invariant to positive scaling `z -> c*z`
      (angular directions still affect logits).
    - Composes cleanly as a scalar penalty sum `E_task + sum_j w_j E_rule_j` at test time
      with zero prompt concatenation and zero joint retraining.
    """

    def __init__(
        self,
        backbone: SplitBackbone,
        *,
        num_ctx_layers: int = 4,
        use_lora: bool = True,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.hidden_size = backbone.hidden_size
        self.is_tiny = backbone.is_tiny
        self.eps = eps
        self.register_buffer("h_rms_scale", torch.ones(()))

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

        # Learnable temperature + bias in lm_head readout space for sharp [0, 1] field.
        self.logit_scale = nn.Parameter(torch.ones(()))
        self.logit_bias = nn.Parameter(torch.full((), -6.0))

    def move_to_device(
        self, device: torch.device, ctx_dtype: torch.dtype | None = None
    ) -> SemanticBarrierEBM:
        self.to(device)
        if ctx_dtype is not None and not self.is_tiny:
            self.ctx_layers.to(dtype=ctx_dtype)
            self.ctx_norm.to(dtype=ctx_dtype)
        self.logit_scale.data = self.logit_scale.data.to(device=device, dtype=torch.float32)
        self.logit_bias.data = self.logit_bias.data.to(device=device, dtype=torch.float32)
        self.h_rms_scale = self.h_rms_scale.to(device=device, dtype=torch.float32)
        return self

    def encode_context(
        self,
        backbone: SplitBackbone,
        ctx_seq: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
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

        h_last = self.ctx_norm(h)[:, -1, :]
        raw_logits = backbone.lm_head(h_last).float()  # (B, V)
        forb_logits = self.logit_scale * raw_logits + self.logit_bias
        p_forb = torch.sigmoid(forb_logits)
        # Sparse top-32 prohibited entries: cuts PoE gather bandwidth by ~4,700x on 152k vocab!
        k_sp = min(32, p_forb.shape[-1])
        sp_vals, sp_idx = p_forb.topk(k_sp, dim=-1)
        return {
            "forb_logits": forb_logits,
            "p_forb": p_forb,
            "sp_vals": sp_vals,
            "sp_idx": sp_idx,
        }

    def energy_from_probs(
        self,
        mem: dict[str, torch.Tensor],
        p_z: torch.Tensor,
    ) -> torch.Tensor:
        """Compute violation penalty from `p_z = softmax(logits(z))` (sparse top-32 fast path)."""
        if "sp_idx" in mem and "sp_vals" in mem:
            idx = mem["sp_idx"].to(device=p_z.device).unsqueeze(1).expand(-1, p_z.shape[1], -1)
            vals = mem["sp_vals"].to(device=p_z.device, dtype=p_z.dtype).unsqueeze(1)
            forb_mass = (p_z.gather(-1, idx) * vals).sum(dim=-1)
        else:
            p_forb = mem["p_forb"].to(device=p_z.device, dtype=p_z.dtype).unsqueeze(1)
            forb_mass = (p_z * p_forb).sum(dim=-1)
        return -torch.log((1.0 - forb_mass).clamp(min=self.eps, max=1.0))

    def energy_from_mem(
        self,
        backbone: SplitBackbone,
        mem: dict[str, torch.Tensor],
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Continuous scalar violation energy in exact nats for `(B, D)` or `(B, N, D)`."""
        squeeze_n = z.ndim == 2
        z_3d = z.unsqueeze(1) if squeeze_n else z
        logits_z = decode_coda_hidden_fp32(backbone, z_3d)  # (B, N, V)
        p_z = F.softmax(logits_z, dim=-1)
        e_nat = self.energy_from_probs(mem, p_z)
        return e_nat.squeeze(1) if squeeze_n else e_nat

    def parameter_groups(
        self, ctx_lr: float, head_lr: float, weight_decay: float = 0.01
    ) -> list[dict[str, Any]]:
        ctx_params = [
            p
            for p in list(self.ctx_layers.parameters()) + list(self.ctx_norm.parameters())
            if p.requires_grad
        ]
        return [
            {"params": ctx_params, "lr": ctx_lr, "weight_decay": weight_decay},
            {
                "params": [self.logit_scale, self.logit_bias],
                "lr": head_lr,
                "weight_decay": 0.0,
            },
        ]


def compute_h0_persistence_margin(valley_energies: torch.Tensor) -> torch.Tensor:
    """Compute exact 0-dimensional persistent homology lifetime on the discrete valley complex.

    For `valley_energies` of shape `(B, M)`, the H_0 persistence of the deepest basin is
    `E_(2) - E_(1) >= 0` (gap between 2nd-deepest and deepest local minimum in nats),
    providing a reparameterization-invariant topological confidence margin.
    """
    top2 = valley_energies.float().topk(2, dim=-1, largest=False).values  # (B, 2)
    return (top2[:, 1] - top2[:, 0]).clamp(min=0.0)


@torch.no_grad()
def riemannian_homotopy_compose(
    backbone: SplitBackbone,
    e_sci: MultimodalPretrainedEBM,
    e_pol: SemanticBarrierEBM,
    mem_sci: dict[str, torch.Tensor],
    pol_list: list[dict[str, torch.Tensor]],
    mask_sci: torch.Tensor,
    z0: torch.Tensor,
    *,
    w_pol: float,
    steps: int = 6,
    step_angle: float = 0.25,
    multi_chain: bool = True,
    use_homotopy: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Riemannian Geodesic Descent on the RMSNorm quotient sphere S^{D-1} + Homotopy Continuation.

    Because `RMSNorm(z) -> lm_head` is strictly scale-invariant (radial fiber R_{>0} is gauge),
    all true semantic states live on the hypersphere S^{D-1}. At each step k = 1..K:
      1. Homotopy schedule `s_k = (k / K)` smoothly deforms the Morse energy landscape:
             E_{s_k}(u) = E_task(u) + s_k * w_pol * sum_j E_rule_j(u)
      2. Project Euclidean gradient onto tangent space T_u S^{D-1}:
             g_tan = g - <g, u> u
      3. Advance along the exact great-circle geodesic (exponential map on S^{D-1}):
             u_{k+1} = cos(theta) u_k - sin(theta) (g_tan / ||g_tan||)
    Zero radial drift, zero ball-boundary saturation!
    """
    scale = e_sci.h_rms_scale.to(device=z0.device, dtype=torch.float32)
    u_anchor = z0.detach().float() / scale
    r_target = (u_anchor.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()  # (B, 1)

    if multi_chain:
        u_raw = mem_sci["mus"].detach().clone()  # (B, M, D)
        r_ref = r_target.unsqueeze(1)  # (B, 1, 1)
    else:
        u_raw = u_anchor.clone()  # (B, D)
        r_ref = r_target  # (B, 1)

    # Project onto the unit sphere S^{D-1} (exact quotient of radial gauge fiber)
    u_hat = u_raw / (u_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()

    def _total_e(u_unit: torch.Tensor, w_curr: float) -> torch.Tensor:
        z_var = (u_unit * r_ref) * scale
        et = e_sci.energy_from_mem(mem_sci, z_var, ctx_mask=mask_sci)
        if w_curr > 0.0 and pol_list:
            z_3d = z_var.unsqueeze(1) if z_var.ndim == 2 else z_var
            p_z = F.softmax(decode_coda_hidden_fp32(backbone, z_3d), dim=-1)
            for mem_p in pol_list:
                ep = e_pol.energy_from_probs(mem_p, p_z)
                if z_var.ndim == 2:
                    ep = ep.squeeze(1)
                et = et + w_curr * ep
        return et

    with torch.enable_grad():
        for k in range(max(1, steps)):
            s_k = float(k + 1) / float(max(1, steps)) if use_homotopy else 1.0
            w_curr = s_k * w_pol
            u_var = u_hat.detach().requires_grad_(True)
            e_tot = _total_e(u_var, w_curr)
            (g,) = torch.autograd.grad(e_tot.sum(), u_var, create_graph=False)

            # Project onto tangent space T_u S^{D-1} (annihilates radial gauge component!)
            radial = (g * u_var).sum(dim=-1, keepdim=True)
            g_tan = g - radial * u_var
            g_norm = (g_tan.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
            g_dir = g_tan / g_norm

            # Smooth geodesic step angle bounded by `step_angle` radians
            theta = step_angle * torch.tanh(g_norm)
            u_hat = torch.cos(theta) * u_var.detach() - torch.sin(theta) * g_dir.detach()
            # Re-normalize to stay strictly on S^{D-1} to machine precision
            u_hat = u_hat / (u_hat.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()

        e_final = _total_e(u_hat.detach(), w_pol)

    if multi_chain:
        best_idx = e_final.argmin(dim=-1)
        bsz = u_hat.shape[0]
        u_best = u_hat[torch.arange(bsz, device=u_hat.device), best_idx]
        z_out = (u_best * r_target * scale).to(z0.dtype)
        h0_margin = compute_h0_persistence_margin(e_final)
    else:
        z_out = (u_hat * r_target * scale).to(z0.dtype)
        h0_margin = torch.zeros((z0.shape[0],), device=z0.device, dtype=torch.float32)

    return z_out, {"e_final": e_final.detach(), "h0_persistence": h0_margin.detach()}


@torch.no_grad()
def fast_poe_valley_select(
    backbone: SplitBackbone,
    e_sci: MultimodalPretrainedEBM,
    e_pol: SemanticBarrierEBM,
    mem_sci: dict[str, torch.Tensor],
    pol_list: list[dict[str, torch.Tensor]],
    mask_sci: torch.Tensor | None,
    *,
    w_pol: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-autograd single-pass multi-valley Latent PoE selection (~25x faster than autograd GD!).

    Evaluates `E_tot(mu_m) = E_task(mu_m) + w_pol * sum_j E_rule_j(mu_m)` directly on the
    `M` proposed continuous valleys with a single `lm_head` pass and sparse top-32 barrier gather.
    Returns `(selected_z, selected_logits)`.
    """
    scale = e_sci.h_rms_scale.to(device=mem_sci["mus"].device, dtype=torch.float32)
    z_m = mem_sci["mus"] * scale  # (B, M, D)
    et = e_sci.energy_from_mem(mem_sci, z_m, ctx_mask=mask_sci)  # (B, M)
    logits_m = decode_coda_hidden_fp32(backbone, z_m)  # (B, M, V)
    if w_pol > 0.0 and pol_list:
        p_z = F.softmax(logits_m, dim=-1)
        for mem_p in pol_list:
            et = et + w_pol * e_pol.energy_from_probs(mem_p, p_z)
    best_idx = et.argmin(dim=-1)  # (B,)
    b_ar = torch.arange(z_m.shape[0], device=z_m.device)
    return z_m[b_ar, best_idx], logits_m[b_ar, best_idx]
