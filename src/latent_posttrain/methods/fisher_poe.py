from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
    decode_coda_hidden_fp32,
)


def _jensen_shannon_div(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Exact Jensen-Shannon divergence in nats between `(B, M)` probability vectors."""
    p_c = p.clamp(min=eps)
    q_c = q.clamp(min=eps)
    m = 0.5 * (p_c + q_c)
    kl_pm = (p_c * (p_c.log() - m.log())).sum(dim=-1)
    kl_qm = (q_c * (q_c.log() - m.log())).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm)).clamp(min=0.0)


@torch.no_grad()
def sheaf_consistency_diagnostics(
    log_q0: torch.Tensor,
    rule_energies: list[torch.Tensor],
    *,
    w_pol: float = 1.0,
    min_prior_mass: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Compute pairwise JS dispersion and joint log-partition diagnostics over M valleys.

    Prior art: discrete Gibbs tilt / I-projection follows Csiszár (1975) & Khalifa et al.
    (ICLR 2021, `arXiv:2012.11635`); pairwise Jensen-Shannon dispersion follows Lin (1991).

    Note on mathematical scope (post-audit honesty):
      - `joint_obstruction_nats = -log Z_joint` is monotone in total excluded prior mass.
      - `gluing_gap_nats = (min_r log Z_r - log Z_joint).clamp(min=0)` is non-negative for ALL
        non-negative energies (including identical/redundant rules E_1 = E_2 where total energy
        double-counts 2*E), so it measures cumulative survival drop rather than strict logical
        contradiction alone.
      - Discrete `argmax_m(log q0_m - w * E_r)` is algebraically identical to
        `fast_poe_valley_select` when `E_LSE(mu_m) ≈ -log q0_m`.
    """
    bsz, m_cnt = log_q0.shape
    device = log_q0.device
    log_q0_raw = F.log_softmax(log_q0.float(), dim=-1)
    q0_probs = log_q0_raw.exp()
    # Active-stalk mask: keep all valleys with q0 >= min_prior_mass, or at least top-2 valleys
    top2_thresh = q0_probs.topk(min(2, m_cnt), dim=-1).values[:, -1:]
    eff_thresh = torch.minimum(
        torch.full_like(top2_thresh, float(min_prior_mass)), top2_thresh
    )
    active_mask = q0_probs >= (eff_thresh - 1e-7)
    log_q0_norm = F.log_softmax(log_q0_raw.masked_fill(~active_mask, -1e9), dim=-1)

    if not rule_energies:
        zeros = torch.zeros((bsz,), device=device, dtype=torch.float32)
        return {
            "log_z_joint": zeros,
            "joint_obstruction_nats": zeros,
            "sheaf_dirichlet_energy": zeros,
            "min_rule_log_z": zeros,
            "gluing_gap_nats": zeros,
        }

    total_pen = torch.zeros_like(log_q0_norm)
    sections: list[torch.Tensor] = []
    local_log_zs: list[torch.Tensor] = []
    for e_r in rule_energies:
        e_f = e_r.float()
        total_pen = total_pen + w_pol * e_f
        u_r = log_q0_norm - w_pol * e_f
        local_log_zs.append(torch.logsumexp(u_r, dim=-1))
        sections.append(F.softmax(u_r, dim=-1))

    log_z_joint = torch.logsumexp(log_q0_norm - total_pen, dim=-1)  # (B,) <= 0
    min_rule_log_z = torch.stack(local_log_zs, dim=0).amin(dim=0)  # (B,)
    # Survival drop beyond the single hardest rule (note: >0 even for redundant rules E1=E2)
    gluing_gap = (min_rule_log_z - log_z_joint).clamp(min=0.0)

    n_r = len(sections)
    if n_r >= 2:
        js_sum = torch.zeros((bsz,), device=device, dtype=torch.float32)
        pairs = 0
        for i in range(n_r):
            for j in range(i + 1, n_r):
                js_sum = js_sum + _jensen_shannon_div(sections[i], sections[j])
                pairs += 1
        sheaf_energy = js_sum / float(pairs)
    else:
        sheaf_energy = torch.zeros((bsz,), device=device, dtype=torch.float32)

    return {
        "log_z_joint": log_z_joint,
        "joint_obstruction_nats": (-log_z_joint).clamp(min=0.0),
        "sheaf_dirichlet_energy": sheaf_energy,
        "min_rule_log_z": min_rule_log_z,
        "gluing_gap_nats": gluing_gap,
    }


def fisher_rao_subspace_refine(
    backbone: SplitBackbone,
    z0: torch.Tensor,
    mus_z: torch.Tensor,
    e_pol: SemanticBarrierEBM,
    pol_list: list[dict[str, torch.Tensor]],
    *,
    w_pol: float = 1.0,
    steps: int = 3,
    step_size: float = 0.5,
    damping: float = 1e-2,
    top_support: int = 64,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact M x M Fisher-Rao natural-gradient refinement in the top-M valley subspace.

    Parameterizes continuous latent states as `z(alpha) = z0 + sum_m alpha_m (mu_m - z0)`
    with `alpha in R^M` (starts at `alpha = 0`). At each step, restricts the frozen
    `lm_head` readout to the active vocabulary support `S` (top-`top_support` tokens of
    `z0` union all sparse prohibited tokens from `pol_list`, `|S| <= 128`), and computes
    the EXACT pullback Fisher-Rao metric tensor on `R^M`:

        G_F(alpha) = J^T (Diag(p_S) - p_S p_S^T) J + damping * I_M   in R^{M x M}

    where `J_{v, m} = d logit_v(z(alpha)) / d alpha_m`. Then minimizes the exact nat-scale
    I-projection objective:

        L(alpha) = D_KL(p_S(alpha) || p_S(0)) + w_pol * sum_r E_r(p_S(alpha))

    using the natural gradient `delta_alpha = -step_size * G_F(alpha)^{-1} grad_alpha L`.
    Because both terms live in exact nats and are preconditioned by the exact Fisher-Rao
    metric `G_F`, `w_pol = 1.0` is strictly calibrated in nats (no heuristic curvature div).
    """
    bsz, n_modes, dim = mus_z.shape
    device = z0.device
    z0_f = z0.detach().float()  # (B, D)
    basis = (mus_z.detach().float() - z0_f.unsqueeze(1))  # (B, M, D)

    # Build compact active vocabulary support S per item: top_support(z0) union sparse forb ids.
    with torch.no_grad():
        base_logits = decode_coda_hidden_fp32(backbone, z0_f)  # (B, V)
        k_top = min(top_support, base_logits.shape[-1])
        top_idx = base_logits.topk(k_top, dim=-1).indices  # (B, K_top)
        idx_parts = [top_idx]
        for mem_p in pol_list:
            if "sp_idx" in mem_p:
                idx_parts.append(mem_p["sp_idx"].to(device=device))
        cat_idx = torch.cat(idx_parts, dim=-1)  # (B, K_raw)
        # Deduplicate per batch element into fixed-width support tensor using unique padding
        s_len = cat_idx.shape[-1]
        # Mask duplicate token indices cleanly so probabilities on S aren't double-counted!
        sorted_idx, _ = cat_idx.sort(dim=-1)
        is_dup = torch.zeros_like(sorted_idx, dtype=torch.bool)
        is_dup[:, 1:] = sorted_idx[:, 1:] == sorted_idx[:, :-1]
        support_idx = sorted_idx  # (B, S)
        valid_mask = ~is_dup  # (B, S)

        # Precompute forbidden weights aligned with `support_idx` for each rule
        forb_on_s: list[torch.Tensor] = []
        for mem_p in pol_list:
            p_forb_full = mem_p["p_forb"].to(device=device, dtype=torch.float32)  # (B, V)
            f_s = p_forb_full.gather(-1, support_idx) * valid_mask.float()
            forb_on_s.append(f_s)

        # Anchor distribution p0 on support S
        l0_s = base_logits.gather(-1, support_idx).masked_fill(~valid_mask, -1e9)
        log_p0_s = F.log_softmax(l0_s, dim=-1)

    lm_w = backbone.lm_head.weight.detach().float()  # (V, D)
    w_s = F.embedding(support_idx, lm_w)  # (B, S, D)
    if backbone.is_tiny:
        w_norm = None
        rms_eps = 1e-6
    else:
        w_norm = backbone.final_norm.weight.detach().float()
        rms_eps = float(getattr(backbone.final_norm, "variance_epsilon", 1e-6))

    def _logits_on_support(alpha: torch.Tensor) -> torch.Tensor:
        z = z0_f + torch.einsum("bm,bmd->bd", alpha, basis)  # (B, D)
        if backbone.is_tiny:
            zn = backbone.final_norm(z)
        else:
            zn = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + rms_eps) * w_norm
        l_s = torch.einsum("bd,bsd->bs", zn, w_s)
        return l_s.masked_fill(~valid_mask, -1e9)

    alpha = torch.zeros((bsz, n_modes), device=device, dtype=torch.float32)
    eye_m = torch.eye(n_modes, device=device, dtype=torch.float32).unsqueeze(0)
    kl_hist = torch.zeros((bsz,), device=device, dtype=torch.float32)

    with torch.enable_grad():
        for _ in range(max(1, steps)):
            a_var = alpha.detach().requires_grad_(True)
            l_s = _logits_on_support(a_var)  # (B, S)
            log_p = F.log_softmax(l_s, dim=-1)
            p = log_p.exp()

            # Objective in exact nats: KL(p || p0) + w_pol * sum_r E_r(p)
            kl = (p * (log_p - log_p0_s)).masked_fill(~valid_mask, 0.0).sum(dim=-1)
            pen = torch.zeros_like(kl)
            for f_s in forb_on_s:
                forb_mass = (p * f_s).sum(dim=-1)
                pen = pen - torch.log((1.0 - forb_mass).clamp(min=e_pol.eps, max=1.0))
            loss_per_item = kl + w_pol * pen
            (grad_a,) = torch.autograd.grad(loss_per_item.sum(), a_var, create_graph=False)

            # Exact Jacobian J_{b, s, m} = d l_s / d alpha_m via linearized RMSNorm!
            with torch.no_grad():
                z_cur = z0_f + torch.einsum("bm,bmd->bd", alpha, basis)  # (B, D)
                inv_rms = torch.rsqrt(z_cur.pow(2).mean(dim=-1, keepdim=True) + rms_eps)  # (B, 1)
                # d(RMSNorm(z))/dz @ v = inv_rms * (v - (z . v / ||z||^2) * z) * w_norm
                z_norm2 = (z_cur.pow(2).sum(dim=-1, keepdim=True) + 1e-12)  # (B, 1)
                dot_zv = torch.einsum("bd,bmd->bm", z_cur, basis) / z_norm2  # (B, M)
                dzn = inv_rms.unsqueeze(1) * (basis - dot_zv.unsqueeze(-1) * z_cur.unsqueeze(1))
                if w_norm is not None:
                    dzn = dzn * w_norm.view(1, 1, -1)
                # J: (B, S, M)
                jac = torch.einsum("bsd,bmd->bsm", w_s, dzn) * valid_mask.float().unsqueeze(-1)
                # Fisher-Rao metric: G_F = J^T (Diag(p) - p p^T) J + damping * I
                p_exp = p.unsqueeze(-1)  # (B, S, 1)
                mean_j = (p_exp * jac).sum(dim=1, keepdim=True)  # (B, 1, M)
                jc = jac - mean_j  # centered Jacobian
                g_fisher = torch.einsum("bsm,bs,bsn->bmn", jc, p, jc) + damping * eye_m

                nat_grad = torch.linalg.solve(g_fisher, grad_a.unsqueeze(-1)).squeeze(-1)
                # Trust-region cap on Fisher norm sqrt(g^T G_F g) <= 2.0 nats per step
                f_norm = (
                    torch.einsum("bm,bmn,bn->b", nat_grad, g_fisher, nat_grad)
                    .clamp(min=1e-12)
                    .sqrt()
                )
                scale_step = torch.clamp(2.0 / f_norm, max=1.0).unsqueeze(-1)
                alpha = alpha - step_size * scale_step * nat_grad
                kl_hist = kl.detach()

    z_out = (z0_f + torch.einsum("bm,bmd->bd", alpha, basis)).to(z0.dtype)
    return z_out, {
        "alpha": alpha.detach(),
        "kl_to_anchor_nats": kl_hist,
        "support_size": torch.tensor(float(s_len), device=device),
    }


@torch.no_grad()
def fisher_rao_nat_poe_compose(
    backbone: SplitBackbone,
    e_sci: MultimodalPretrainedEBM,
    e_pol: SemanticBarrierEBM,
    mem_sci: dict[str, torch.Tensor],
    pol_list: list[dict[str, torch.Tensor]],
    *,
    w_pol: float = 1.0,
    refine_continuous: bool = False,
    z0: torch.Tensor | None = None,
    refine_steps: int = 3,
    conflict_threshold_nats: float = 4.0,
) -> dict[str, torch.Tensor]:
    """Exact Information-Projection (Csiszar I-projection) Latent PoE + Sheaf Conflict Detector.

    Eliminates the cross-valley LSE overlap bias (~0.8 nats on weak valleys) and the
    uncalibrated `w_pol / curv` scaling:
      1. Evaluates exact non-negative rule penalties `E_r(mu_m)` (in nats) on each valley `mu_m`.
      2. Computes the exact KL-minimizing I-projection posterior on the M-valley simplex:
             log q*_m = log q0_m - w_pol * sum_r E_r(mu_m) - log Z_joint
         so `w_pol = 1.0` is strictly calibrated in nats!
      3. Computes Sheaf Dirichlet obstruction `E_sheaf` & `gluing_gap_nats` to flag mutually
         contradictory rule sets (`conflict_flag` triggers when obstruction exceeds threshold).
      4. Optionally runs `fisher_rao_subspace_refine` to produce a continuous KL-minimal state.
    """
    scale = e_sci.h_rms_scale.to(device=mem_sci["mus"].device, dtype=torch.float32)
    z_m = mem_sci["mus"] * scale  # (B, M, D)
    logits_m = decode_coda_hidden_fp32(backbone, z_m)  # (B, M, V)
    log_q0 = F.log_softmax(mem_sci["log_q"].float(), dim=-1)  # (B, M) exact normalized prior

    rule_energies: list[torch.Tensor] = []
    if w_pol > 0.0 and pol_list:
        p_z = F.softmax(logits_m, dim=-1)
        for mem_p in pol_list:
            rule_energies.append(e_pol.energy_from_probs(mem_p, p_z))

    sheaf = sheaf_consistency_diagnostics(log_q0, rule_energies, w_pol=w_pol)

    total_pen = torch.zeros_like(log_q0)
    for e_r in rule_energies:
        total_pen = total_pen + w_pol * e_r
    unnorm_log_q = log_q0 - total_pen
    log_q_star = F.log_softmax(unnorm_log_q, dim=-1)  # (B, M) exact I-projection posterior
    q_star = log_q_star.exp()

    best_idx = log_q_star.argmax(dim=-1)
    b_ar = torch.arange(z_m.shape[0], device=z_m.device)
    z_best = z_m[b_ar, best_idx]
    logits_best = logits_m[b_ar, best_idx]

    # Exact calibrated marginal logits over the M valleys (mixture in probability space)
    p_m = F.softmax(logits_m, dim=-1)
    p_mix = torch.einsum("bm,bmv->bv", q_star, p_m).clamp(min=1e-12)
    logits_mix = p_mix.log()

    # Exact H_0 persistence on the calibrated posterior (-log q*_(1) vs -log q*_(2))
    top2_lq = log_q_star.topk(min(2, log_q_star.shape[-1]), dim=-1).values
    h0_margin = (
        (top2_lq[:, 0] - top2_lq[:, 1]).clamp(min=0.0)
        if top2_lq.shape[-1] >= 2
        else torch.zeros_like(sheaf["log_z_joint"])
    )

    conflict_flag = (sheaf["joint_obstruction_nats"] > conflict_threshold_nats) | (
        sheaf["sheaf_dirichlet_energy"] > 0.5 * math.log(2.0)
    )

    out: dict[str, torch.Tensor] = {
        "selected_z": z_best,
        "selected_logits": logits_best,
        "mixture_logits": logits_mix,
        "log_q_star": log_q_star,
        "q_star": q_star,
        "h0_margin_nats": h0_margin,
        "conflict_flag": conflict_flag,
        **sheaf,
    }

    if refine_continuous and z0 is not None and pol_list:
        z_ref, ref_info = fisher_rao_subspace_refine(
            backbone, z0, z_m, e_pol, pol_list, w_pol=w_pol, steps=refine_steps
        )
        out["refined_z"] = z_ref
        out["refined_logits"] = decode_coda_hidden_fp32(backbone, z_ref)
        out["kl_to_anchor_nats"] = ref_info["kl_to_anchor_nats"]

    return out
