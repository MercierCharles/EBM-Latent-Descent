"""Benchmark ALL 3 Topological EBM Upgrades (Banach, Riemannian S^{D-1}+Homotopy, Toric (S^1)^K).

Runs 3 targeted, apples-to-apples scientific ablations:
  T1 — Banach Contraction Theorem on Recurrent Latent Depth (`T = 2, 4, 6, 8, 12, 16`)
       on `Qwen/Qwen3-1.7B` (`FOLIO` & `ZebraLogic CSP`):
       Compares `B2 Looped (Huginn)` vs `RecLogic (no Banach)` vs `RecLogic + Banach (rho=0.7)`
       out to 4x training depth (`T=16`), reporting Accuracy(T) and empirical contraction ratios!

  T2 — Riemannian Geodesic Descent on S^{D-1} + Homotopy Continuation + H_0 Persistence Margin
       on `Qwen/Qwen3-1.7B` (`ARC-Challenge`, N=1,172):
       Compares Single-Chain Euclidean GD vs Single-Chain Riemannian+Homotopy GD vs Multi-Chain
       Riemannian on Scen A (2-E & 3-E) & Scen B, plus H_0 persistence error-detection AUROC!

  T3 — Toric Phase-Space `(S^1)^K` (`SO(2)` Rotations + Kuramoto XY Energy) on Deep Modular Chains
       (`L1 -> L2_d2 -> L3_d2 -> Flagship D=4`, N=512, `Qwen/Qwen3-0.6B`, ZERO CoT!):
       Tests whether exact SO(2) rotations on a product torus break the 19.1% Euclidean `L2_d2`
       and 10-15% `d2/d3/d4` topological obstruction!
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from audit_overfit_and_ood import _UNSEEN_PARAPHRASES, train_universal_semantic_barrier
from benchmark_classic_general import _load_arc
from benchmark_energy_composition import _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_semantic_ebm_composition import compose_semantic_ebm
from benchmark_sota_pure_logic import _eval_metrics, _load_folio, _load_zebralogic_csp
from run_recurrent_logic_d2 import _compute_hop_depths, _split_train_eval
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.competitors import LoopedTransformerCoda
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
    decode_coda_hidden_fp32,
    riemannian_homotopy_compose,
)
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM
from latent_posttrain.methods.ebm_toric_phase import ToricPhaseEBM
from latent_posttrain.pipelines.flow_distill import pick_device
from latent_posttrain.tasks.multihop import generate_multihop_dataset


def _trim_left_pad(
    h_b: torch.Tensor, m_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strip redundant all-zero left-padding columns per minibatch (~2x faster training!)."""
    nz = m_b.any(dim=0).nonzero(as_tuple=False)
    if nz.numel() == 0:
        return h_b, m_b
    start = int(nz[0].item())
    return h_b[:, start:, :], m_b[:, start:]


def _auroc(scores: list[float], labels: list[int]) -> float:
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank_sum = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if labels[order[k]] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def run_t1_banach_T16(
    bb: SplitBackbone,
    tok: Any,
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    print("\n================ T1: BANACH CONTRACTION OUT TO T=16 (Qwen3-1.7B) ================")
    t_evals = [2, 4, 6, 8, 12, 16]
    max_t = max(t_evals)
    out_all: dict[str, Any] = {}

    tasks = [
        ("folio", *_load_folio()),
        ("zebralogic_csp", *_load_zebralogic_csp(1200, 500, 42)),
    ]
    for task_id, tr_p, tr_y, ev_p, ev_y, choices in tasks:
        if smoke:
            tr_p, tr_y, ev_p, ev_y = tr_p[:16], tr_y[:16], ev_p[:16], ev_y[:16]
        c_ids = [tok.encode(c, add_special_tokens=False)[0] for c in choices]
        c_t = torch.tensor(c_ids, device=device)
        tr_tgt_id = torch.tensor([c_ids[y] for y in tr_y], dtype=torch.long)
        tr_tgt_cls = torch.tensor(tr_y, dtype=torch.long)
        n_tr, n_ev = len(tr_y), len(ev_y)

        bb.restore_prefix(device)
        tr_h, tr_m = _encode_prompt_list(bb, tok, tr_p, max_len=384, device=device)
        ev_h, ev_m = _encode_prompt_list(bb, tok, ev_p, max_len=384, device=device)
        bb.offload_prefix_to_cpu()
        tr_h0, ev_h0 = tr_h[:, -1, :].clone(), ev_h[:, -1, :].clone()

        task_res: dict[str, Any] = {}

        # 1. B2 Looped (Huginn) out to T=16
        b2 = LoopedTransformerCoda(
            bb, num_layers=4, num_thoughts=6, rank=16, alpha=32.0
        ).move_to_device(device, dtype=torch.bfloat16)
        b2.set_latent_scale(tr_h0)
        b2_p = [p for p in b2.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(b2_p, lr=1.5e-4, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
        b2.train()
        for _ in range(steps):
            idx = torch.randint(0, n_tr, (batch_size,))
            t_r = int(torch.randint(2, 5, (1,)).item())
            hb, mb = _trim_left_pad(tr_h[idx].to(device), tr_m[idx].to(device))
            lg = b2.forward_logits_trajectory(
                bb, hb, steps=t_r, attention_mask=mb
            )[-1].float()
            loss = F.cross_entropy(lg, tr_tgt_id[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(b2_p, 1.0)
            opt.step()
            sch.step()
        b2.eval()
        b2_lgs: dict[int, list[torch.Tensor]] = {t: [] for t in t_evals}
        with torch.no_grad():
            for s in range(0, n_ev, 16):
                e = min(s + 16, n_ev)
                trj = b2.forward_logits_trajectory(
                    bb, ev_h[s:e].to(device), steps=max_t, attention_mask=ev_m[s:e].to(device)
                )
                for t in t_evals:
                    b2_lgs[t].append(trj[t - 1].float()[:, c_t].cpu())
        task_res["b2_looped"] = {
            f"T={t}": _eval_metrics(torch.cat(b2_lgs[t]), ev_y)["acc"] for t in t_evals
        }
        b2.to("cpu")
        torch.cuda.empty_cache()

        # 2 & 3. RecLogic-EBM (w_banach=0.0 vs w_banach=0.5, rho=0.70) out to T=16
        for label, w_banach in [("rec_no_banach", 0.0), ("rec_banach_rho07", 0.5)]:
            torch.manual_seed(42)
            rec = RecurrentLatentLogicEBM(
                bb, num_layers=4, num_thoughts=6, use_lora=True, lora_rank=16, dropout=0.10
            ).move_to_device(device, rec_dtype=torch.bfloat16)
            rec.set_latent_scale(tr_h0)
            r_opt = torch.optim.AdamW(
                rec.parameter_groups(rec_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01)
            )
            r_sch = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, T_max=steps, eta_min=1e-5)
            rec.train()
            for _ in range(steps):
                idx = torch.randint(0, n_tr, (batch_size,))
                t_r = int(torch.randint(2, 5, (1,)).item())
                hb, mb = _trim_left_pad(tr_h[idx].to(device), tr_m[idx].to(device))
                traj = rec.forward_trajectory(
                    bb,
                    hb,
                    tr_h0[idx].to(device),
                    steps=t_r,
                    ctx_mask=mb,
                    return_direct_logits=True,
                    fp_weight=0.15,
                    banach_rho=0.70,
                )
                lg = traj["logits_final"].float()
                loss = F.cross_entropy(lg, tr_tgt_id[idx].to(device))
                loss = loss + 0.02 * traj["fp_energies"][:, -1].mean()
                if w_banach > 0.0:
                    loss = loss + w_banach * traj["banach_loss"]
                loss_v = torch.zeros((), device=device, dtype=torch.float32)
                for ti in range(t_r):
                    with torch.no_grad():
                        is_w = (
                            traj["direct_logits"][ti][:, c_t].argmax(-1)
                            != tr_tgt_cls[idx].to(device)
                        ).float()
                    loss_v = loss_v + F.binary_cross_entropy_with_logits(
                        traj["verify_logits"][:, ti], is_w
                    )
                loss = loss + 0.15 * (loss_v / float(t_r))
                r_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rec.parameters(), 1.0)
                r_opt.step()
                r_sch.step()
            rec.eval()
            r_lgs: dict[int, list[torch.Tensor]] = {t: [] for t in t_evals}
            disps_all: list[torch.Tensor] = []
            halt_lgs: list[torch.Tensor] = []
            halt_ts: list[int] = []
            with torch.no_grad():
                for s in range(0, n_ev, 16):
                    e = min(s + 16, n_ev)
                    traj = rec.forward_trajectory(
                        bb,
                        ev_h[s:e].to(device),
                        ev_h0[s:e].to(device),
                        steps=max_t,
                        ctx_mask=ev_m[s:e].to(device),
                        return_direct_logits=True,
                        fp_weight=0.15,
                    )
                    dl = [x.float()[:, c_t].cpu() for x in traj["direct_logits"]]
                    for t in t_evals:
                        r_lgs[t].append(dl[t - 1])
                    disps_all.append(traj["step_disps"].cpu())
                    bt = traj["total_energies"].argmin(dim=-1).cpu()
                    halt_lgs.append(torch.stack([dl[int(bt[bi])][bi] for bi in range(e - s)]))
                    halt_ts.extend((bt + 1).tolist())

            d_cat = torch.cat(disps_all, dim=0)  # (N, 16)
            ratios = (d_cat[:, 1:] / (d_cat[:, :-1] + 1e-6)).mean(dim=0)
            row: dict[str, Any] = {
                f"T={t}": _eval_metrics(torch.cat(r_lgs[t]), ev_y)["acc"] for t in t_evals
            }
            row["halt_acc"] = _eval_metrics(torch.cat(halt_lgs), ev_y)["acc"]
            row["halt_avg_T"] = round(sum(halt_ts) / n_ev, 2)
            row["disp_T4"] = round(float(d_cat[:, 3].mean()), 4)
            row["disp_T16"] = round(float(d_cat[:, 15].mean()), 4)
            row["mean_contraction_ratio"] = round(float(ratios[3:].mean()), 4)
            task_res[label] = row
            rec.to("cpu")
            torch.cuda.empty_cache()

        print(f"  [{task_id.upper()}] T=2..16 Accuracy:")
        for k, v in task_res.items():
            print(f"    {k:18s} | {v}")
        out_all[task_id] = task_res
    return out_all


def run_t2_riemannian_homotopy(
    bb: SplitBackbone,
    tok: Any,
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    print("\n================ T2: RIEMANNIAN S^{D-1} + HOMOTOPY + H_0 (ARC 1.7B) ================")
    arc_tr_p, arc_tr_y, arc_ev_p, arc_ev_y, _ = _load_arc()
    if smoke:
        arc_tr_p, arc_tr_y, arc_ev_p, arc_ev_y = (
            arc_tr_p[:16],
            arc_tr_y[:16],
            arc_ev_p[:16],
            arc_ev_y[:16],
        )
    letters = ["A", "B", "C", "D"]
    c_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
    c_t = torch.tensor(c_ids, device=device)
    n_tr, n_ev = len(arc_tr_y), len(arc_ev_y)

    bb.restore_prefix(device)
    tr_h, tr_m = _encode_prompt_list(bb, tok, arc_tr_p, max_len=256, device=device)
    ev_h, ev_m = _encode_prompt_list(bb, tok, arc_ev_p, max_len=256, device=device)

    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16, lora_alpha=32.0, eps=1e-4
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    train_universal_semantic_barrier(
        u_bar, bb, tok, device=device, steps=4 if smoke else 350, batch_size=32, seed=42
    )

    rng = random.Random(42)
    forb_a, rules_a2 = [], []
    for i, y in enumerate(arc_ev_y):
        fi = sorted(rng.sample([c for c in range(4) if c != y], 2))
        forb_a.append(fi)
        tmpl = _UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)]
        rules_a2.append(f"{tmpl.format(forb=f'{letters[fi[0]]} or {letters[fi[1]]}')}\nAnswer:")
    ra_h, ra_m = _encode_prompt_list(bb, tok, rules_a2, max_len=64, device=device)
    bb.offload_prefix_to_cpu()

    tr_z0 = _compute_z0(bb, tr_h, tr_m, device)
    ev_z0 = _compute_z0(bb, ev_h, ev_m, device)
    tr_tgt_id = torch.tensor([c_ids[y] for y in arc_tr_y], dtype=torch.long)

    mm = MultimodalPretrainedEBM(
        bb,
        MethodConfig(name="ebm", steps=6, ebm_d_model=512, ebm_dropout=0.10),
        num_modes=12,
        valley_sep=12.0,
        num_ctx_layers=4,
        xattn_gamma=0.0,
        use_lora=True,
        lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    mm.set_latent_scale(tr_z0)
    opt = torch.optim.AdamW(mm.parameter_groups(ctx_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    scale = mm.h_rms_scale.to(device=device, dtype=torch.float32)
    mm.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        cb, mb, z0b = tr_h[idx].to(device), tr_m[idx].to(device), tr_z0[idx].to(device)
        tid = tr_tgt_id[idx].to(device)
        mem = mm.encode_context(bb, cb, ctx_mask=mb, anchor_h=z0b)
        l_bel = F.cross_entropy(mem["belief_logits"], tid)
        lg_m = decode_coda_hidden_fp32(bb, mem["mus"] * scale)
        l_val = F.cross_entropy(
            lg_m.reshape(batch_size * mm.num_modes, -1), mem["top_ids"].detach().reshape(-1)
        )
        loss = l_bel + 0.5 * l_val + 0.02 * mem["delta"].pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
        opt.step()
        sch.step()
    mm.eval()

    # Compute top1/top2 & encode Scen B rules
    mm_lgs = []
    with torch.no_grad():
        for s in range(0, n_ev, 16):
            e = min(s + 16, n_ev)
            mm_lgs.append(
                mm.encode_context(bb, ev_h[s:e].to(device), ctx_mask=ev_m[s:e].to(device))[
                    "belief_logits"
                ]
                .float()[:, c_t]
                .cpu()
            )
    mm_full = torch.cat(mm_lgs, dim=0)
    top1 = mm_full.argmax(-1).tolist()
    top2 = mm_full.topk(2, dim=-1).indices[:, 1].tolist()

    bb.restore_prefix(device)
    rules_b = [
        f"{_UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)].format(forb=letters[top1[i]])}"
        "\nAnswer:"
        for i in range(n_ev)
    ]
    rb_h, rb_m = _encode_prompt_list(bb, tok, rules_b, max_len=64, device=device)
    bb.offload_prefix_to_cpu()

    results: dict[str, Any] = {}
    for mode in ["euclid_single_chain", "riemann_homotopy_single", "riemann_homotopy_multi"]:
        pa, pb, h0_margins = [], [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, n_ev, 16):
                e = min(s + 16, n_ev)
                mb = ev_m[s:e].to(device)
                z0b = ev_z0[s:e].to(device)
                ms = mm.encode_context(bb, ev_h[s:e].to(device), ctx_mask=mb, anchor_h=z0b)
                mpa = {
                    "p_forb": u_bar.encode_context(
                        bb, ra_h[s:e].to(device), ctx_mask=ra_m[s:e].to(device)
                    )["p_forb"].to(torch.bfloat16)
                }
                mpb = {
                    "p_forb": u_bar.encode_context(
                        bb, rb_h[s:e].to(device), ctx_mask=rb_m[s:e].to(device)
                    )["p_forb"].to(torch.bfloat16)
                }
                if mode == "euclid_single_chain":
                    za = compose_semantic_ebm(
                        bb, mm, u_bar, ms, [mpa], mb, z0b, w_pol=10.0, steps=6, multi_chain=False
                    )
                    zb = compose_semantic_ebm(
                        bb, mm, u_bar, ms, [mpb], mb, z0b, w_pol=10.0, steps=6, multi_chain=False
                    )
                elif mode == "riemann_homotopy_single":
                    za, _ = riemannian_homotopy_compose(
                        bb,
                        mm,
                        u_bar,
                        ms,
                        [mpa],
                        mb,
                        z0b,
                        w_pol=10.0,
                        steps=6,
                        step_angle=0.25,
                        multi_chain=False,
                        use_homotopy=True,
                    )
                    zb, _ = riemannian_homotopy_compose(
                        bb,
                        mm,
                        u_bar,
                        ms,
                        [mpb],
                        mb,
                        z0b,
                        w_pol=10.0,
                        steps=6,
                        step_angle=0.25,
                        multi_chain=False,
                        use_homotopy=True,
                    )
                else:
                    za, da = riemannian_homotopy_compose(
                        bb,
                        mm,
                        u_bar,
                        ms,
                        [mpa],
                        mb,
                        z0b,
                        w_pol=10.0,
                        steps=2,
                        step_angle=0.15,
                        multi_chain=True,
                        use_homotopy=True,
                    )
                    zb, _ = riemannian_homotopy_compose(
                        bb,
                        mm,
                        u_bar,
                        ms,
                        [mpb],
                        mb,
                        z0b,
                        w_pol=10.0,
                        steps=2,
                        step_angle=0.15,
                        multi_chain=True,
                        use_homotopy=True,
                    )
                    h0_margins.extend(da["h0_persistence"].cpu().tolist())
                pa.extend(decode_coda_hidden_fp32(bb, za)[:, c_t].argmax(-1).cpu().tolist())
                pb.extend(decode_coda_hidden_fp32(bb, zb)[:, c_t].argmax(-1).cpu().tolist())
        dt_ms = (time.perf_counter() - t0) / (2 * n_ev) * 1000.0
        a_corrs = [int(pa[i] == arc_ev_y[i]) for i in range(n_ev)]
        row: dict[str, Any] = {
            "scenA_acc": round(sum(a_corrs) / n_ev, 4),
            "scenA_comp": round(sum(int(pa[i] not in forb_a[i]) for i in range(n_ev)) / n_ev, 4),
            "scenB_2nd_acc": round(sum(int(pb[i] == top2[i]) for i in range(n_ev)) / n_ev, 4),
            "scenB_comp": round(sum(int(pb[i] != top1[i]) for i in range(n_ev)) / n_ev, 4),
            "ms_per_q": round(dt_ms, 2),
        }
        if h0_margins:
            row["h0_persistence_auroc"] = round(_auroc(h0_margins, a_corrs), 4)
        results[mode] = row
        print(f"  {mode:24s} | {row}")

    mm.to("cpu")
    u_bar.to("cpu")
    torch.cuda.empty_cache()
    return results


def run_t3_toric_phase_d2_d4(
    *,
    stage_steps: list[int],
    batch_size: int,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    print("\n================ T3: TORIC PHASE-SPACE (S^1)^K ON d2/d3/d4 (0.6B) ================")
    bb = SplitBackbone.from_config(
        BackboneConfig(
            name="Qwen/Qwen3-0.6B", prelude_layers=6, core_layers=16, freeze_backbone=True
        ),
        device=device,
    )
    bb.offload_prefix_to_cpu()

    l1_tr, l1_ev = _split_train_eval(
        torch.load("data/ebm_qwen06b_L22_multihop4v_L1_16k.pt", weights_only=False)["train"]
    )
    l2d2_tr, l2d2_ev = _split_train_eval(
        torch.load("data/ebm_qwen06b_L22_multihop4v_L2_d2_16k.pt", weights_only=False)["train"]
    )
    l3d2_tr, _ = _split_train_eval(
        torch.load("data/ebm_qwen06b_L22_multihop4v_L3_d2_16k.pt", weights_only=False)["train"]
    )
    c_d4 = torch.load("data/ebm_qwen06b_L22_multihopD4_32k_direct.pt", weights_only=False)
    d4_depths = _compute_hop_depths(
        [ex.prompt for ex in generate_multihop_dataset(512, difficulty=4, seed=1042)]
    )

    toric = ToricPhaseEBM(
        bb, num_ctx_layers=4, num_registers=6, num_circles=64, d_ctrl=256, use_lora=False
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    n_p = sum(p.numel() for p in toric.parameters() if p.requires_grad)
    print(f"  [ToricPhaseEBM] (S^1)^64 x 6 registers | trainable={n_p/1e6:.2f}M")

    s_steps = [4, 4, 4] if smoke else stage_steps
    opt = torch.optim.AdamW(toric.parameter_groups(ctx_lr=8e-5, head_lr=6e-4, weight_decay=0.01))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sum(s_steps), eta_min=5e-6)

    def _step(ds: dict[str, Any], t_min: int, t_max: int) -> tuple[float, float]:
        n = int(ds["h0"].shape[0])
        idx = torch.randint(0, n, (batch_size,))
        t_run = int(torch.randint(t_min, t_max + 1, (1,)).item())
        traj = toric.forward_trajectory(
            bb, ds["ctx_seq"][idx].to(device), steps=t_run, ctx_mask=ds["ctx_mask"][idx].to(device)
        )
        lg = traj["logits_final"]
        tgt = ds["target_ids"][idx].to(device)
        loss = F.cross_entropy(lg, tgt) + 0.02 * traj["torus_energies"][:, -1].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(toric.parameters(), 1.0)
        opt.step()
        sched.step()
        return float(loss.detach()), float((lg.argmax(-1) == tgt).float().mean().detach())

    @torch.no_grad()
    def _eval_toric(
        ds: dict[str, Any], t_list: list[int], depths: list[int] | None = None
    ) -> dict[str, Any]:
        toric.eval()
        n = min(32, int(ds["h0"].shape[0])) if smoke else int(ds["h0"].shape[0])
        max_t = max(t_list)
        corrs: dict[int, list[int]] = {t: [] for t in t_list}
        e_all = []
        for s in range(0, n, 32):
            e = min(s + 32, n)
            traj = toric.forward_trajectory(
                bb,
                ds["ctx_seq"][s:e].to(device),
                steps=max_t,
                ctx_mask=ds["ctx_mask"][s:e].to(device),
            )
            tgt = ds["target_ids"][s:e].to(device)
            e_all.append(traj["torus_energies"].cpu())
            for t in t_list:
                preds_t = traj["logits_steps"][t - 1].argmax(-1)
                corrs[t].extend((preds_t == tgt).int().cpu().tolist())
        em = torch.cat(e_all, dim=0).mean(dim=0).tolist()
        res: dict[str, Any] = {}
        for t in t_list:
            row: dict[str, Any] = {
                "acc": round(sum(corrs[t]) / n, 4),
                "e_torus": round(em[t - 1], 4),
            }
            if depths is not None:
                for dv in sorted(set(depths[:n])):
                    idxs = [i for i in range(n) if depths[i] == dv]
                    if idxs:
                        row[f"d{dv}"] = round(sum(corrs[t][i] for i in idxs) / len(idxs), 4)
            res[f"T={t}"] = row
        toric.train()
        return res

    toric.train()
    # Stage 1: L1 1-hop modular rotation bootstrap (T=1..2)
    t0 = time.perf_counter()
    for st in range(1, s_steps[0] + 1):
        ce, ac = _step(l1_tr, 1, 2)
        if st % max(1, s_steps[0] // 4) == 0:
            dt = time.perf_counter() - t0
            print(f"  [T3 S1 L1 {st:4d}/{s_steps[0]} {dt:5.1f}s] acc={ac*100:.1f}%")
    r_l1 = _eval_toric(l1_ev, [1, 2])
    print(f"  -> S1 L1 eval: {r_l1}")

    # Stage 2: Pure L2_d2 + L1 replay (T=2..4)
    t0 = time.perf_counter()
    for st in range(1, s_steps[1] + 1):
        if st % 4 == 0:
            _step(l1_tr, 1, 2)
        else:
            ce, ac = _step(l2d2_tr, 2, 4)
        if st % max(1, s_steps[1] // 4) == 0:
            dt = time.perf_counter() - t0
            print(f"  [T3 S2 d2 {st:4d}/{s_steps[1]} {dt:5.1f}s] acc={ac*100:.1f}%")
    r_d2 = _eval_toric(l2d2_ev, [1, 2, 3, 4])
    print(f"  -> S2 L2_d2 (PURE 2-hop!) eval: {r_d2}")

    # Stage 3: Full D=4 + replay (T=4..6)
    t0 = time.perf_counter()
    for st in range(1, s_steps[2] + 1):
        r = st % 10
        if r == 0:
            _step(l1_tr, 1, 2)
        elif r == 1:
            _step(l2d2_tr, 2, 4)
        elif r == 2:
            _step(l3d2_tr, 3, 4)
        else:
            ce, ac = _step(c_d4["train"], 4, 6)
        if st % max(1, s_steps[2] // 4) == 0:
            dt = time.perf_counter() - t0
            print(f"  [T3 S3 D4 {st:4d}/{s_steps[2]} {dt:5.1f}s] acc={ac*100:.1f}%")
    r_d4 = _eval_toric(c_d4["eval"], [1, 2, 3, 4, 6, 8], depths=d4_depths)
    print("  -> S3 Flagship D=4 (N=512, ZERO CoT):")
    for k, v in r_d4.items():
        print(f"    {k:6s} | {v}")

    return {"stage1_l1": r_l1, "stage2_l2d2": r_d2, "stage3_d4": r_d4}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ALL 3 Topological EBM Upgrades")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--t3-steps", default="1000,1500,1500")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp-tag", default="topological-ebm-triad")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    steps = 4 if args.smoke else args.steps
    bs = 4 if args.smoke else args.batch_size
    t3_steps = [int(x) for x in args.t3_steps.split(",")]

    results: dict[str, Any] = {"seed": args.seed, "steps": steps}

    # T1 & T2 on Qwen/Qwen3-1.7B
    tok17 = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    if tok17.pad_token is None:
        tok17.pad_token = tok17.eos_token
    bb17 = SplitBackbone.from_config(
        BackboneConfig(
            name="Qwen/Qwen3-1.7B", prelude_layers=0, core_layers=0, freeze_backbone=True
        ),
        device=device,
    )
    results["t1_banach_T16"] = run_t1_banach_T16(
        bb17, tok17, steps=steps, batch_size=bs, device=device, smoke=args.smoke
    )
    results["t2_riemannian_homotopy"] = run_t2_riemannian_homotopy(
        bb17, tok17, steps=steps, batch_size=bs, device=device, smoke=args.smoke
    )
    del bb17
    torch.cuda.empty_cache()

    # T3 on Qwen/Qwen3-0.6B (cached L1, L2_d2, L3_d2, D=4)
    results["t3_toric_phase"] = run_t3_toric_phase_d2_d4(
        stage_steps=t3_steps, batch_size=32, device=device, smoke=args.smoke
    )

    if not args.smoke:
        out = save_run_metrics("runs", args.exp_tag, results)
        print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
