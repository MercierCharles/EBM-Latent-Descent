"""Break the Order-3 Modular Parity Wall (d2, d3, d4) with RecurrentLatentLogicEBM.

Every prior static 1-shot EBM (including our 65.8% flagship) scored 10.2% (random) on
`L2_d2` (2-hop chains `(a ± d1 ± d2) mod 10`) because a single shallow pass runs out of
sequential depth.

Here we train `RecurrentLatentLogicEBM` (4 weight-shared cloned Qwen3 layers iterating
over `M=6` continuous thought registers for `T` recurrent steps, ZERO CoT!) using a
SINGLE persistent AdamW optimizer and progressive depth-matched supervision:
  - Stage 1 (L1, 1-hop): supervise at T=1..2 -> masters 1-hop modular arithmetic (100%)
    and teaches fixed-point invariance.
  - Stage 2 (L2_d2 + replay L1): supervise L1 at T=1,2 and L2_d2 ONLY at T in {2,3,4}
    so step t=1 is free to compute intermediate hop-1 state in Z_1 and step t=2..4 computes d2!
  - Stage 3 (L3_d2 + L3 + replay L1, L2_d2): generalize d2 to 3-line contexts with distractors.
  - Stage 4 (D=4 32k + replay L1, L2_d2, L3_d2): full flagship D=4 (d0, d1, d2, d3, d4)
    evaluated across T = 1, 2, 3, 4, 6, 8 + Energy-Guided Adaptive Halting!
"""

from __future__ import annotations

import argparse
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM
from latent_posttrain.pipelines.common import decode_from_core_seq
from latent_posttrain.pipelines.flow_distill import pick_device
from latent_posttrain.tasks.multihop import generate_multihop_dataset


def _compute_hop_depths(prompts: list[str]) -> list[int]:
    """Compute exact sequential update chain depth (0..D) for each multihop prompt."""
    depths: list[int] = []
    for p in prompts:
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        q_m = re.search(r"What is ([a-z])\?", p)
        if not q_m:
            depths.append(0)
            continue
        target = q_m.group(1)
        dmap: dict[str, int] = {v: 0 for v in "abcdef"}
        for ln in lines:
            m_upd = re.match(r"^([a-z])\s*=\s*\(([a-z])\s*[+-]\s*\d+\)", ln)
            if m_upd:
                dst, src = m_upd.group(1), m_upd.group(2)
                dmap[dst] = dmap[src] + 1
        depths.append(dmap.get(target, 0))
    return depths


@torch.no_grad()
def eval_cache_over_T(
    model: RecurrentLatentLogicEBM,
    backbone: SplitBackbone,
    eval_data: dict[str, Any],
    *,
    t_list: list[int],
    device: torch.device,
    depths: list[int] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    model.eval()
    n = int(eval_data["h0"].shape[0])
    max_t = max(t_list)
    per_t_corr: dict[int, list[int]] = {t: [] for t in t_list}
    per_t_ce: dict[int, list[float]] = {t: [] for t in t_list}
    all_fp_e: list[torch.Tensor] = []
    all_tot_e: list[torch.Tensor] = []
    halt_corr: list[int] = []
    halt_steps: list[int] = []

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        ctx_b = eval_data["ctx_seq"][s:e].to(device)
        h_seq_b = eval_data["h_seq"][s:e].to(device)
        mask_b = eval_data["ctx_mask"][s:e].to(device)
        h0_b = eval_data["h0"][s:e].to(device)
        tgt_b = eval_data["target_ids"][s:e].to(device)

        traj = model.forward_trajectory(backbone, ctx_b, h0_b, steps=max_t, ctx_mask=mask_b)
        all_fp_e.append(traj["fp_energies"].cpu())
        all_tot_e.append(traj["total_energies"].cpu())

        for t in t_list:
            lg = decode_from_core_seq(
                backbone, h_seq_b, traj["h_steps"][t - 1], attention_mask=mask_b
            ).float()
            ce = F.cross_entropy(lg, tgt_b, reduction="none")
            pr = lg.argmax(-1)
            per_t_corr[t].extend((pr == tgt_b).to(torch.int64).cpu().tolist())
            per_t_ce[t].extend(ce.cpu().tolist())

        # Energy-guided adaptive halting: pick t* = argmin_t total_energies(x, Z_t)
        best_t = traj["total_energies"].argmin(dim=-1)  # (B,) 0-indexed
        h_halt = torch.stack(
            [traj["h_steps"][int(best_t[bi])][bi] for bi in range(e - s)], dim=0
        )
        lg_h = decode_from_core_seq(backbone, h_seq_b, h_halt, attention_mask=mask_b).float()
        halt_corr.extend((lg_h.argmax(-1) == tgt_b).to(torch.int64).cpu().tolist())
        halt_steps.extend((best_t + 1).cpu().tolist())

    fp_mean = torch.cat(all_fp_e, dim=0).mean(dim=0).tolist()
    out: dict[str, Any] = {}
    for t in t_list:
        row: dict[str, Any] = {
            "acc": round(sum(per_t_corr[t]) / n, 4),
            "ce": round(sum(per_t_ce[t]) / n, 4),
            "fp_energy": round(fp_mean[t - 1], 4),
        }
        if depths is not None:
            for d_val in sorted(set(depths)):
                idxs = [i for i, dv in enumerate(depths) if dv == d_val]
                if idxs:
                    row[f"d{d_val}"] = round(
                        sum(per_t_corr[t][i] for i in idxs) / len(idxs), 4
                    )
        out[f"T={t}"] = row
    out["energy_halt"] = {
        "acc": round(sum(halt_corr) / n, 4),
        "avg_T": round(sum(halt_steps) / n, 2),
    }
    return out


def _split_train_eval(
    cache_train: dict[str, Any], n_eval: int = 512
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministic non-overlapping train/eval split for train-only caches."""
    n = int(cache_train["h0"].shape[0])
    cut = n - n_eval
    tr = {k: (v[:cut] if torch.is_tensor(v) else v) for k, v in cache_train.items()}
    ev = {k: (v[cut:] if torch.is_tensor(v) else v) for k, v in cache_train.items()}
    return tr, ev


def _sample_batch(
    data: dict[str, Any], batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(data["h0"].shape[0])
    idx = torch.randint(0, n, (batch_size,))
    return (
        data["ctx_seq"][idx].to(device),
        data["h_seq"][idx].to(device),
        data["ctx_mask"][idx].to(device),
        data["h0"][idx].to(device),
        data["target_ids"][idx].to(device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RecurrentLatentLogicEBM d2/d3/d4 Breakthrough")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-thoughts", type=int, default=6)
    parser.add_argument("--stage-steps", default="800,1600,1200,1400")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rec-lr", type=float, default=6e-5)
    parser.add_argument("--head-lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="recurrent-logic-ebm-d2-d4")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    s_steps = [int(x) for x in args.stage_steps.split(",")]
    assert len(s_steps) == 4

    bb = SplitBackbone.from_config(
        BackboneConfig(name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True),
        device=device,
    )

    print("=== Loading Precomputed Multihop Caches (L1, L2_d2, L3_d2, L3, D4_32k) ===")
    l1_tr, l1_ev = _split_train_eval(
        torch.load("data/ebm_qwen06b_L22_multihop4v_L1_16k.pt", weights_only=False)["train"]
    )
    l2d2_tr, l2d2_ev = _split_train_eval(
        torch.load("data/ebm_qwen06b_L22_multihop4v_L2_d2_16k.pt", weights_only=False)["train"]
    )
    l3d2_tr, _ = _split_train_eval(
        torch.load("data/ebm_qwen06b_L22_multihop4v_L3_d2_16k.pt", weights_only=False)["train"]
    )
    l3_tr, _ = _split_train_eval(
        torch.load("data/ebm_qwen06b_L22_multihop4v_L3_16k.pt", weights_only=False)["train"]
    )
    c_d4 = torch.load("data/ebm_qwen06b_L22_multihopD4_32k_direct.pt", weights_only=False)

    # Exact hop-depth labels for the 512 flagship D=4 eval samples (seed=1042)
    d4_eval_ex = generate_multihop_dataset(512, difficulty=4, seed=1042)
    d4_depths = _compute_hop_depths([ex.prompt for ex in d4_eval_ex])

    model = RecurrentLatentLogicEBM(
        bb, num_layers=args.num_layers, num_thoughts=args.num_thoughts, use_lora=False
    ).move_to_device(device, rec_dtype=torch.bfloat16)
    model.set_latent_scale(c_d4["train"]["h0"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[RecurrentLogicEBM] layers={args.num_layers} thoughts={args.num_thoughts} "
        f"trainable={n_params/1e6:.2f}M"
    )

    # SINGLE persistent AdamW optimizer across all 4 stages (prevents catastrophic forgetting!)
    opt = torch.optim.AdamW(
        model.parameter_groups(rec_lr=args.rec_lr, head_lr=args.head_lr, weight_decay=0.01)
    )
    total_steps = sum(s_steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-6)

    def _train_step(
        dataset: dict[str, Any],
        t_min: int,
        t_max: int,
        supervise_all: bool = False,
    ) -> tuple[float, float]:
        ctx_b, h_seq_b, mask_b, h0_b, tgt_b = _sample_batch(dataset, args.batch_size, device)
        t_run = int(torch.randint(t_min, t_max + 1, (1,)).item())
        traj = model.forward_trajectory(bb, ctx_b, h0_b, steps=t_run, ctx_mask=mask_b)

        if supervise_all:
            # Easy d0/d1 replay: supervise both early & final steps -> teaches fixed point!
            lg1 = decode_from_core_seq(
                bb, h_seq_b, traj["h_steps"][0], attention_mask=mask_b
            ).float()
            lgf = decode_from_core_seq(
                bb, h_seq_b, traj["h_final"], attention_mask=mask_b
            ).float()
            loss_ce = 0.5 * F.cross_entropy(lg1, tgt_b) + 0.5 * F.cross_entropy(lgf, tgt_b)
            # Encourage low fixed-point residual on final step (stable equilibrium).
            loss_fp = 0.05 * traj["fp_energies"][:, -1].mean()
            lg_eval = lgf
        else:
            # Multi-hop d2/d3/d4: supervise ONLY the final step T so steps 1..T-1 are FREE
            # to compute intermediate hop states in continuous latent scratchpad Z_t!
            lg_eval = decode_from_core_seq(
                bb, h_seq_b, traj["h_final"], attention_mask=mask_b
            ).float()
            loss_ce = F.cross_entropy(lg_eval, tgt_b)
            loss_fp = 0.02 * traj["fp_energies"][:, -1].mean()

        # Train verification energy head: low energy when correct, high energy when wrong!
        with torch.no_grad():
            is_wrong = (lg_eval.argmax(-1) != tgt_b).float()
        v_e = traj["verify_energies"][:, -1]
        loss_ver = 0.10 * F.mse_loss(torch.tanh(v_e), is_wrong)

        loss = loss_ce + loss_fp + loss_ver
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        acc = float((lg_eval.argmax(-1) == tgt_b).float().mean().detach())
        return float(loss_ce.detach()), acc

    stage_results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # STAGE 1: L1 (1-hop arithmetic bootstrap, T=1..2)
    # ------------------------------------------------------------------
    print(f"\n=== STAGE 1: L1 1-Hop Bootstrap ({s_steps[0]} steps, T=1..2) ===")
    model.train()
    t0 = time.perf_counter()
    ema_ce, ema_acc = 2.3, 0.1
    for st in range(1, s_steps[0] + 1):
        ce, ac = _train_step(l1_tr, t_min=1, t_max=2, supervise_all=True)
        ema_ce = 0.95 * ema_ce + 0.05 * ce
        ema_acc = 0.95 * ema_acc + 0.05 * ac
        if st % 200 == 0 or st == s_steps[0]:
            dt = time.perf_counter() - t0
            print(f"  [S1 {st:4d}/{s_steps[0]} {dt:5.1f}s] ce={ema_ce:.3f} acc={ema_acc*100:.1f}%")
    r_s1 = eval_cache_over_T(model, bb, l1_ev, t_list=[1, 2], device=device)
    print(f"  -> L1 eval: {r_s1}")
    stage_results["stage1_l1"] = r_s1

    # ------------------------------------------------------------------
    # STAGE 2: PURE d2 BREAKTHROUGH (L2_d2 at T=2..4 + 25% L1 replay)
    # ------------------------------------------------------------------
    print(f"\n=== STAGE 2: PURE d2 Breakthrough ({s_steps[1]} steps, T=2..4 + L1 replay) ===")
    model.train()
    t0 = time.perf_counter()
    ema_d2_ce, ema_d2_acc = 2.3, 0.1
    for st in range(1, s_steps[1] + 1):
        if st % 4 == 0:
            _train_step(l1_tr, t_min=1, t_max=2, supervise_all=True)
        else:
            ce, ac = _train_step(l2d2_tr, t_min=2, t_max=4, supervise_all=False)
            ema_d2_ce = 0.95 * ema_d2_ce + 0.05 * ce
            ema_d2_acc = 0.95 * ema_d2_acc + 0.05 * ac
        if st % 200 == 0 or st == s_steps[1]:
            print(
                f"  [S2 {st:4d}/{s_steps[1]} {time.perf_counter()-t0:5.1f}s] "
                f"d2_ce={ema_d2_ce:.3f} d2_acc={ema_d2_acc*100:.1f}%"
            )
    r_s2_d2 = eval_cache_over_T(model, bb, l2d2_ev, t_list=[1, 2, 3, 4, 6], device=device)
    r_s2_l1 = eval_cache_over_T(model, bb, l1_ev, t_list=[1, 2], device=device)
    print(f"  -> L2_d2 (PURE d2!) eval: {r_s2_d2}")
    print(f"  -> L1 replay check:       {r_s2_l1}")
    stage_results["stage2_l2d2"] = r_s2_d2
    stage_results["stage2_l1"] = r_s2_l1

    # ------------------------------------------------------------------
    # STAGE 3: L3_d2 + L3 + replay (generalize d2 with distractors, T=2..4)
    # ------------------------------------------------------------------
    print(f"\n=== STAGE 3: L3 + L3_d2 Distractor Generalization ({s_steps[2]} steps) ===")
    model.train()
    t0 = time.perf_counter()
    ema_ce, ema_acc = 2.0, 0.2
    for st in range(1, s_steps[2] + 1):
        r = st % 10
        if r == 0:
            ce, ac = _train_step(l1_tr, t_min=1, t_max=2, supervise_all=True)
        elif r in (1, 2):
            ce, ac = _train_step(l2d2_tr, t_min=2, t_max=4, supervise_all=False)
        elif r in (3, 4, 5, 6):
            ce, ac = _train_step(l3d2_tr, t_min=2, t_max=4, supervise_all=False)
        else:
            ce, ac = _train_step(l3_tr, t_min=2, t_max=4, supervise_all=False)
        ema_ce = 0.95 * ema_ce + 0.05 * ce
        ema_acc = 0.95 * ema_acc + 0.05 * ac
        if st % 300 == 0 or st == s_steps[2]:
            dt = time.perf_counter() - t0
            print(f"  [S3 {st:4d}/{s_steps[2]} {dt:5.1f}s] ce={ema_ce:.3f} acc={ema_acc*100:.1f}%")
    r_s3_d4 = eval_cache_over_T(
        model, bb, c_d4["eval"], t_list=[1, 2, 3, 4, 6], device=device, depths=d4_depths
    )
    print(f"  -> D4 eval after S3: {r_s3_d4}")
    stage_results["stage3_d4"] = r_s3_d4

    # ------------------------------------------------------------------
    # STAGE 4: Full D=4 (32k) + Replay (T=3..6) -> Flagship Evaluation!
    # ------------------------------------------------------------------
    print(f"\n=== STAGE 4: Full Multihop D=4 + Replay ({s_steps[3]} steps, T=3..6) ===")
    model.train()
    t0 = time.perf_counter()
    ema_ce, ema_acc = 1.5, 0.4
    for st in range(1, s_steps[3] + 1):
        r = st % 10
        if r == 0:
            ce, ac = _train_step(l1_tr, t_min=1, t_max=2, supervise_all=True)
        elif r == 1:
            ce, ac = _train_step(l2d2_tr, t_min=2, t_max=4, supervise_all=False)
        elif r == 2:
            ce, ac = _train_step(l3d2_tr, t_min=2, t_max=4, supervise_all=False)
        else:
            ce, ac = _train_step(c_d4["train"], t_min=3, t_max=6, supervise_all=False)
        ema_ce = 0.95 * ema_ce + 0.05 * ce
        ema_acc = 0.95 * ema_acc + 0.05 * ac
        if st % 350 == 0 or st == s_steps[3]:
            dt = time.perf_counter() - t0
            print(f"  [S4 {st:4d}/{s_steps[3]} {dt:5.1f}s] ce={ema_ce:.3f} acc={ema_acc*100:.1f}%")

    r_final_d4 = eval_cache_over_T(
        model, bb, c_d4["eval"], t_list=[1, 2, 3, 4, 6, 8], device=device, depths=d4_depths
    )
    print("\n=== FINAL FLAGSHIP MULTIHOP D=4 (N=512, ZERO CoT) ===")
    for k, v in r_final_d4.items():
        print(f"  {k:12s} | {v}")
    stage_results["final_d4"] = r_final_d4

    out = save_run_metrics("runs", args.exp_tag, stage_results)
    torch.save(model.state_dict(), out.parent / "recurrent_logic_ebm.pt")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
