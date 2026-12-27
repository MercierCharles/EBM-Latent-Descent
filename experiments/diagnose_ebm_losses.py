"""Forensic audit of every source of loss in PretrainedEnergyModule & Compositional EBM.

Measures on ARC-Challenge (N=1,172, Qwen3-0.6B):
  1. Exact Bayesian-masking upper bounds of Greedy, B0-LoRA, and LoRA-EBM (Scen A & B).
  2. Decomposition of E_science: ||grad e_quad|| vs ||grad e_xattn|| (is E_science 99% a sphere?).
  3. Whether E_science's energy surface preserves Top-2 ranking when pushed away from Top-1.
  4. Whether single-token h_k at Layer 22 has full controllability over frozen Coda logits
     (or if h_seq[:-1] context bleed limits steerability).
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F
from benchmark_b0_lora_vs_ebm import B0LoRACoda
from benchmark_energy_composition import _CHOICES, _load_arc_test_texts
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule
from latent_posttrain.pipelines.common import decode_from_core_seq
from latent_posttrain.pipelines.flow_distill import pick_device


def main() -> None:
    torch.manual_seed(42)
    rng = random.Random(42)
    device = pick_device()

    backbone_name = "Qwen/Qwen3-0.6B"
    b_cfg = BackboneConfig(
        name=backbone_name, prelude_layers=6, core_layers=16, freeze_backbone=True
    )
    bb = SplitBackbone.from_config(b_cfg, device=device)
    tok = AutoTokenizer.from_pretrained(backbone_name)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in _CHOICES]
    choice_t = torch.tensor(choice_ids, device=device)

    arc_eval = torch.load("data/ebm_qwen06b_L22_arc_challenge.pt", weights_only=False)["eval"]
    arc_texts = _load_arc_test_texts()
    gold = [g for _, g in arc_texts]
    n = len(gold)

    # Load E_science & B0-LoRA
    m_cfg = MethodConfig(
        name="ebm",
        steps=8,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.1,
        ebm_step_size=0.25,
    )
    e_sci = PretrainedEnergyModule(
        bb, m_cfg, num_ctx_layers=4, xattn_gamma=1.0, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    e_sci.load_state_dict(
        torch.load(
            "runs/20261226-103758-lora-ebm-qwen06b-arc-arc/ebm_pretrained.pt",
            weights_only=True,
            map_location=device,
        )
    )
    e_sci.eval()

    lora_sci = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    lora_sci.load_state_dict(
        torch.load("runs/b0_lora_arc_qwen06b.pt", weights_only=True, map_location=device)
    )
    lora_sci.eval()

    # Build Scenario A forbidden masks (same seed=42 as benchmark_energy_composition.py)
    scen_a_forb = [sorted(rng.sample([c for c in range(4) if c != g], 2)) for g in gold]

    # 1. Compute 4-way logits for Greedy, B0-LoRA, and LoRA-EBM (K=8)
    lg_greedy, lg_lora, lg_ebm = [], [], []
    # Also decompose grad e_quad vs grad e_xattn at u0 and at u_k
    g_quad_norms, g_xattn_norms, delta_ratios = [], [], []
    # Also check how much e_quad vs e_xattn changes along the 4 choice directions
    e_ebm_top2_better_quad = 0
    e_ebm_top2_better_xattn = 0
    e_ebm_top2_better_tot = 0

    scale = e_sci.h_rms_scale.to(device=device, dtype=torch.float32)

    # First estimate average Layer-22 latent direction per answer choice (for probing E_science)
    choice_vecs = torch.zeros(4, bb.hidden_size, device=device)
    choice_cnts = torch.zeros(4, device=device)

    for s in range(0, n, 32):
        e = min(s + 32, n)
        ctx_b = arc_eval["ctx_seq"][s:e].to(device)
        mask_b = arc_eval["ctx_mask"][s:e].to(device)
        h0_b = arc_eval["h0"][s:e].to(device)
        h_seq_b = arc_eval["h_seq"][s:e].to(device)

        with torch.no_grad():
            g_lg = bb.run_coda(h_seq_b, attention_mask=mask_b)[:, -1, :].float()[:, choice_t]
            l_lg = lora_sci.forward_logits(bb, h_seq_b, attention_mask=mask_b).float()[:, choice_t]
            mem = e_sci.encode_context(bb, ctx_b, ctx_mask=mask_b)
            hk, _ = e_sci.refine_from_mem(
                mem,
                h0_b,
                steps=8,
                step_size=0.25,
                epsilon=0.80,
                relative_eps=True,
                ctx_mask=mask_b,
            )
            e_lg = decode_from_core_seq(bb, h_seq_b, hk, attention_mask=mask_b).float()[
                :, choice_t
            ]
            lg_greedy.append(g_lg.cpu())
            lg_lora.append(l_lg.cpu())
            lg_ebm.append(e_lg.cpu())

            # Collect delta_u per predicted choice
            du = (hk.float() - h0_b.float()) / scale
            preds = e_lg.argmax(-1)
            for c in range(4):
                sel = preds == c
                if sel.any():
                    choice_vecs[c] += du[sel].sum(dim=0)
                    choice_cnts[c] += sel.sum()

            # Ball saturation ratio
            u0 = h0_b.float() / scale
            ratio = du.norm(dim=-1) / (0.80 * u0.norm(dim=-1).clamp(min=1e-6))
            delta_ratios.append(ratio.cpu())

        # Gradient decomposition at h0 and at hk
        with torch.enable_grad():
            u_probe = (h0_b.detach().float() / scale).requires_grad_(True)
            mu = mem["mu"].detach()
            e_q = 0.5 * (u_probe - mu).pow(2).mean(dim=-1)
            (gq,) = torch.autograd.grad(e_q.sum(), u_probe, create_graph=False)

            q = e_sci.h_in(u_probe.unsqueeze(1))
            for blk in e_sci.score_blocks:
                q = blk(q, mem["ctx_mem"].detach(), ctx_mask=mask_b)
            pe = mem["ctx_pool"].detach().unsqueeze(1).expand_as(q)
            e_x = e_sci.xattn_energy_head(torch.cat([q, pe, q * pe], dim=-1)).squeeze(-1).squeeze(1)
            (gx,) = torch.autograd.grad(e_x.sum(), u_probe, create_graph=False)

            g_quad_norms.append(gq.norm(dim=-1).detach().cpu())
            g_xattn_norms.append(gx.norm(dim=-1).detach().cpu())

    choice_vecs = choice_vecs / choice_cnts.clamp(min=1.0).unsqueeze(-1)
    choice_vecs = F.normalize(choice_vecs, dim=-1)

    lg_greedy_t = torch.cat(lg_greedy, dim=0)
    lg_lora_t = torch.cat(lg_lora, dim=0)
    lg_ebm_t = torch.cat(lg_ebm, dim=0)

    # 2. Oracle Bayesian-masking ceiling on Scenario A (eliminate 2 wrongs)
    print("=== 1. ORACLE BAYESIAN-MASKING UPPER BOUND (Scenario A: -2 wrong choices) ===")
    for name, lgt in [
        ("Greedy (K=0)", lg_greedy_t),
        ("B0 LoRA (T=1)", lg_lora_t),
        ("LoRA EBM (K=8)", lg_ebm_t),
    ]:
        raw_acc = sum(int(lgt[i].argmax().item() == gold[i]) for i in range(n)) / n
        masked_ok = 0
        for i in range(n):
            row = lgt[i].clone()
            for f in scen_a_forb[i]:
                row[f] = -1e9
            masked_ok += int(row.argmax().item() == gold[i])
        print(
            f"  {name:16s} | Unconditional Acc: {raw_acc*100:5.2f}% | "
            f"Oracle Masked Scen-A Ceiling: {masked_ok/n*100:5.2f}%"
        )

    # 3. Gradient decomposition: e_quad vs e_xattn
    gq_all = torch.cat(g_quad_norms)
    gx_all = torch.cat(g_xattn_norms)
    ratio_all = torch.cat(delta_ratios)
    frac_xattn = (gx_all / (gq_all + gx_all + 1e-12)).mean().item()
    print("\n=== 2. E_SCIENCE LANDSCAPE DECOMPOSITION (Quad Sphere vs XAttn Residual) ===")
    print(f"  Mean ||grad e_quad||  : {gq_all.mean().item():.6f}")
    print(f"  Mean ||grad e_xattn|| : {gx_all.mean().item():.6f}")
    print(
        f"  XAttn share of grad   : {frac_xattn*100:.2f}%  "
        f"(Quad sphere = {(1-frac_xattn)*100:.2f}%)"
    )
    sat_pct = (ratio_all > 0.98).float().mean().item() * 100
    print(
        f"  Ball usage (||du|| / 0.8||u0||): mean={ratio_all.mean().item():.3f}, "
        f"max={ratio_all.max().item():.3f}, saturated(>0.98)={sat_pct:.1f}%"
    )

    # 4. Probe E_science energy ranking of Top-2 vs Top-3/4 along choice directions
    top_order = lg_ebm_t.argsort(dim=-1, descending=True)  # (N, 4): [top1, top2, top3, top4]
    with torch.no_grad():
        for s in range(0, n, 64):
            e = min(s + 64, n)
            ctx_b = arc_eval["ctx_seq"][s:e].to(device)
            mask_b = arc_eval["ctx_mask"][s:e].to(device)
            h0_b = arc_eval["h0"][s:e].to(device)
            mem = e_sci.encode_context(bb, ctx_b, ctx_mask=mask_b)
            u0 = h0_b.float() / scale  # (B, D)
            step_r = 0.35 * u0.norm(dim=-1, keepdim=True)  # probe radius
            # Build 4 candidate states u0 + step_r * choice_vecs[c]
            cands_u = u0.unsqueeze(1) + step_r.unsqueeze(1) * choice_vecs.unsqueeze(0)  # (B, 4, D)
            mu = mem["mu"].unsqueeze(1)
            eq = 0.5 * (cands_u - mu).pow(2).mean(dim=-1)  # (B, 4)
            q = e_sci.h_in(cands_u)
            for blk in e_sci.score_blocks:
                q = blk(q, mem["ctx_mem"], ctx_mask=mask_b)
            pe = mem["ctx_pool"].unsqueeze(1).expand_as(q)
            ex = e_sci.xattn_energy_head(torch.cat([q, pe, q * pe], dim=-1)).squeeze(-1)
            etot = eq + ex
            for i in range(e - s):
                t1 = int(top_order[s + i, 0].item())
                t2 = int(top_order[s + i, 1].item())
                others = [c for c in range(4) if c != t1]
                # Lowest energy among non-top1 choices
                best_q = min(others, key=lambda c: float(eq[i, c]))
                best_x = min(others, key=lambda c: float(ex[i, c]))
                best_t = min(others, key=lambda c: float(etot[i, c]))
                e_ebm_top2_better_quad += int(best_q == t2)
                e_ebm_top2_better_xattn += int(best_x == t2)
                e_ebm_top2_better_tot += int(best_t == t2)

    print("\n=== 3. DOES E_SCIENCE RANK TOP-2 LOWER ENERGY THAN TOP-3/4? (random = 33.3%) ===")
    print(f"  e_quad  picks true Top-2: {e_ebm_top2_better_quad/n*100:.2f}%")
    print(f"  e_xattn picks true Top-2: {e_ebm_top2_better_xattn/n*100:.2f}%")
    print(f"  e_total picks true Top-2: {e_ebm_top2_better_tot/n*100:.2f}%")

    # 5. Direct Coda-controllability test: if we optimize hk DIRECTLY with exact Bayes-masked
    #    logits (upper bound of single-token Layer-22 latent steering!), how high can we get?
    print("\n=== 4. LAYER-22 SINGLE-TOKEN STEERABILITY CEILING (context bleed check) ===")
    # Test on first 256 examples: optimize hk with exact Coda grad on masked target
    n_sub = 256
    ctrl_comp, ctrl_acc, ctrl_2nd = 0, 0, 0
    for s in range(0, n_sub, 32):
        e = min(s + 32, n_sub)
        h_seq_b = arc_eval["h_seq"][s:e].to(device)
        mask_b = arc_eval["ctx_mask"][s:e].to(device)
        h0_b = arc_eval["h0"][s:e].to(device)
        # Target = 2nd-best science choice of E_science (Scenario B oracle)
        t2_b = top_order[s:e, 1].to(device)
        u = (h0_b.float() / scale).clone().detach()
        for _ in range(10):
            u_var = u.detach().requires_grad_(True)
            lg = decode_from_core_seq(
                bb, h_seq_b, (u_var * scale).to(h0_b.dtype), attention_mask=mask_b
            ).float()[:, choice_t]
            loss = F.cross_entropy(lg, t2_b)
            (g,) = torch.autograd.grad(loss, u_var)
            u = u_var.detach() - 0.5 * g / (g.norm(dim=-1, keepdim=True) + 1e-6)
        with torch.no_grad():
            lg_f = decode_from_core_seq(
                bb, h_seq_b, (u * scale).to(h0_b.dtype), attention_mask=mask_b
            ).float()[:, choice_t]
            preds = lg_f.argmax(-1).cpu().tolist()
        for i, p in enumerate(preds):
            ctrl_2nd += int(p == int(top_order[s + i, 1].item()))
            ctrl_comp += int(p != int(top_order[s + i, 0].item()))
            ctrl_acc += int(p == gold[s + i])
    print(
        f"  Direct L22 steering to 2nd-Best (10 steps, N={n_sub}): "
        f"Compliance={ctrl_comp/n_sub*100:.2f}%, 2ndBest_recov={ctrl_2nd/n_sub*100:.2f}%"
    )


if __name__ == "__main__":
    main()
