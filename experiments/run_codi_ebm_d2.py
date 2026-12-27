"""Break the Order-3+ Modular Parity Wall (d2, d3, d4) with CODI-Style Latent Distillation + EBM.

Why did outcome-only `RecurrentLatentLogicEBM` stop at 19.1% on `L2_d2` and 41.4% on `D=4`?
With ONLY final-answer supervision at step T, backpropagating credit through `T` recurrent
transformer loops hits the modular parity saddle point: the model has no signal telling
step `t=1` which intermediate hop to compute in continuous thought space `Z_t`.

Inspired by CODI (Continuous CoT via Self-Distillation, 2025) + Energy-Guided Latent Reasoning,
we distill intermediate CoT reasoning steps into the `M=6` continuous thought registers `Z_t`
of `RecurrentLatentLogicEBM` during TRAINING ONLY, then discard CoT 100% at INFERENCE:
  - Variant A (`codi_chain`): Generic CoT step distillation — supervises ONLY the single
    answer slot `Z_t[:, -1]` with the hop-t intermediate value along the target's dependency chain.
  - Variant B (`codi_register`): Full latent working-memory distillation — supervises thought
    slots `0..3` with `(a_t, b_t, c_t, d_t)`, slot `4` with line-t RHS, and slot `5` (`-1`)
    with `state_t[target_var]` at each step `t=1..T` (clamped for `t > L` to induce exact
    Fixed-Point Equilibrium `fp_energy -> 0`).

At test time: ZERO CoT, ZERO step labels, ZERO line counts — only the direct prompt ->
`RecurrentLatentLogicEBM` (`T=1..8` + `Energy Halt = argmin_t E_t`) -> `slot_logits[:, -1]`.
"""

from __future__ import annotations

import argparse
import re
import time
from typing import Any

import torch
import torch.nn.functional as F
from run_d2_breakthrough import generate_pure_d2_4var_samples
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM
from latent_posttrain.pipelines.flow_distill import pick_device
from latent_posttrain.tasks.multihop import generate_multihop_dataset

VARS = ("a", "b", "c", "d")


def _parse_multihop_traces(
    prompts: list[str],
    digit_tok_ids: list[int],
    max_t: int = 6,
) -> dict[str, torch.Tensor]:
    """Deterministically parse CoT step traces & dependency chains for training supervision.

    Returns tensors of token IDs (full vocabulary IDs for '0'..'9'):
      - `reg_targets`: `(N, max_t, 6)` -> at step `t` (1-indexed), slots 0..3 = (a,b,c,d),
        slot 4 = RHS of line `t` (or final answer if `t > L`), slot 5 = state_t[target_var].
      - `chain_targets`: `(N, max_t)` -> at step `t`, the t-th value along the target's
        exact dependency chain (clamped at final answer once `t >= depth`).
      - `num_lines`: `(N,)` number of update lines `L`.
      - `depths`: `(N,)` exact sequential dependency depth of `target_var` (`0..4`).
      - `final_ids`: `(N,)` final answer token ID (for 100% alignment assertion!).
    """
    n = len(prompts)
    reg_t = torch.zeros((n, max_t, 6), dtype=torch.long)
    chain_t = torch.zeros((n, max_t), dtype=torch.long)
    num_lines = torch.zeros((n,), dtype=torch.long)
    depths = torch.zeros((n,), dtype=torch.long)
    final_ids = torch.zeros((n,), dtype=torch.long)

    for i, p in enumerate(prompts):
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        m_init = re.search(r"mod\s+(\d+);\s*init\s+(.+)", lines[0])
        assert m_init is not None, f"Cannot parse init line: {lines[0]!r}"
        mod = int(m_init.group(1))
        state: dict[str, int] = {}
        for part in m_init.group(2).split(","):
            k, v = part.strip().split("=")
            state[k.strip()] = int(v.strip())

        q_m = re.search(r"What is ([a-z])\?", lines[-1])
        assert q_m is not None, f"Cannot parse question: {lines[-1]!r}"
        target_var = q_m.group(1)

        # Track each variable's dependency chain of intermediate computed values!
        var_chain: dict[str, list[int]] = {v: [] for v in VARS}
        var_depth: dict[str, int] = {v: 0 for v in VARS}
        step_states: list[tuple[dict[str, int], int]] = []

        for ln in lines[1:-1]:
            m_upd = re.match(r"^([a-z])\s*=\s*\(([a-z])\s*([+-])\s*(\d+)\)", ln)
            if not m_upd:
                continue
            dst, src, op, delta_s = m_upd.groups()
            delta = int(delta_s)
            new_val = (state[src] + delta) % mod if op == "+" else (state[src] - delta) % mod
            state[dst] = new_val
            var_depth[dst] = var_depth[src] + 1
            var_chain[dst] = var_chain[src] + [new_val]
            step_states.append((dict(state), new_val))

        L = len(step_states)
        num_lines[i] = L
        depths[i] = var_depth[target_var]
        ans_val = state[target_var]
        final_ids[i] = digit_tok_ids[ans_val]

        # Build register targets for t = 1..max_t (clamped at last line L for fixed point)
        for t_idx in range(max_t):
            st_map, rhs_val = step_states[min(t_idx, L - 1)] if L > 0 else (state, ans_val)
            for vi, vn in enumerate(VARS):
                reg_t[i, t_idx, vi] = digit_tok_ids[st_map[vn]]
            reg_t[i, t_idx, 4] = digit_tok_ids[rhs_val if t_idx < L else ans_val]
            reg_t[i, t_idx, 5] = digit_tok_ids[st_map[target_var]]

        # Build dependency-chain targets for t = 1..max_t
        ch = var_chain[target_var] if var_chain[target_var] else [ans_val]
        for t_idx in range(max_t):
            val = ch[min(t_idx, len(ch) - 1)]
            chain_t[i, t_idx] = digit_tok_ids[val]

    return {
        "reg_targets": reg_t,
        "chain_targets": chain_t,
        "num_lines": num_lines,
        "depths": depths,
        "final_ids": final_ids,
    }


def _attach_traces_and_split(
    cache_part: dict[str, Any],
    traces: dict[str, torch.Tensor],
    *,
    n_eval: int = 0,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    # Strict alignment verification: zero chance of label/prompt mismatch!
    match = float((traces["final_ids"] == cache_part["target_ids"]).float().mean().item())
    assert match == 1.0, f"Trace alignment mismatch: {match:.4f}"

    merged = dict(cache_part)
    merged.update(traces)
    if n_eval <= 0:
        return merged, None
    n = int(merged["h0"].shape[0])
    cut = n - n_eval
    tr = {k: (v[:cut] if torch.is_tensor(v) else v) for k, v in merged.items()}
    ev = {k: (v[cut:] if torch.is_tensor(v) else v) for k, v in merged.items()}
    return tr, ev


def _auroc_binary(scores: list[float], labels: list[int]) -> float:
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


@torch.no_grad()
def evaluate_codi_ebm(
    model: RecurrentLatentLogicEBM,
    backbone: SplitBackbone,
    eval_data: dict[str, Any],
    *,
    t_list: list[int],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Strict zero-CoT evaluation: uses ONLY direct prompt -> slot_logits[:, -1] & Energy Halt."""
    model.eval()
    n = int(eval_data["h0"].shape[0])
    max_t = max(t_list)
    depths = eval_data["depths"].tolist()

    per_t_corr: dict[int, list[int]] = {t: [] for t in t_list}
    per_t_ce: dict[int, list[float]] = {t: [] for t in t_list}
    all_fp_e: list[torch.Tensor] = []
    halt_corr: list[int] = []
    halt_steps: list[int] = []
    halt_confs: list[float] = []
    halt_neg_e: list[float] = []

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        ctx_b = eval_data["ctx_seq"][s:e].to(device)
        mask_b = eval_data["ctx_mask"][s:e].to(device)
        h0_b = eval_data["h0"][s:e].to(device)
        tgt_b = eval_data["target_ids"][s:e].to(device)

        traj = model.forward_trajectory(
            backbone, ctx_b, h0_b, steps=max_t, ctx_mask=mask_b, return_slot_logits=True
        )
        all_fp_e.append(traj["fp_energies"].cpu())

        for t in t_list:
            lg = traj["slot_logits"][t - 1][:, -1, :].float()
            ce = F.cross_entropy(lg, tgt_b, reduction="none")
            pr = lg.argmax(-1)
            per_t_corr[t].extend((pr == tgt_b).to(torch.int64).cpu().tolist())
            per_t_ce[t].extend(ce.cpu().tolist())

        # Energy-guided adaptive halting: argmin_t total_energies(x, Z_t) (zero line-count leak!)
        best_t = traj["total_energies"].argmin(dim=-1)
        lg_h = torch.stack(
            [traj["slot_logits"][int(best_t[bi])][bi, -1, :] for bi in range(e - s)], dim=0
        ).float()
        probs_h = torch.softmax(lg_h, dim=-1)
        confs_h, preds_h = probs_h.max(dim=-1)
        min_e = traj["total_energies"].min(dim=-1).values

        halt_corr.extend((preds_h == tgt_b).to(torch.int64).cpu().tolist())
        halt_steps.extend((best_t + 1).cpu().tolist())
        halt_confs.extend(confs_h.cpu().tolist())
        halt_neg_e.extend((-min_e).cpu().tolist())

    fp_mean = torch.cat(all_fp_e, dim=0).mean(dim=0).tolist()
    out: dict[str, Any] = {}
    for t in t_list:
        row: dict[str, Any] = {
            "acc": round(sum(per_t_corr[t]) / n, 4),
            "ce": round(sum(per_t_ce[t]) / n, 4),
            "fp_energy": round(fp_mean[t - 1], 4),
        }
        for d_val in sorted(set(depths)):
            idxs = [i for i, dv in enumerate(depths) if dv == d_val]
            if idxs:
                row[f"d{d_val}"] = round(sum(per_t_corr[t][i] for i in idxs) / len(idxs), 4)
        out[f"T={t}"] = row

    halt_row: dict[str, Any] = {
        "acc": round(sum(halt_corr) / n, 4),
        "avg_T": round(sum(halt_steps) / n, 2),
        "conf_auroc": round(_auroc_binary(halt_confs, halt_corr), 4),
        "energy_auroc": round(_auroc_binary(halt_neg_e, halt_corr), 4),
    }
    for d_val in sorted(set(depths)):
        idxs = [i for i, dv in enumerate(depths) if dv == d_val]
        if idxs:
            halt_row[f"d{d_val}"] = round(sum(halt_corr[i] for i in idxs) / len(idxs), 4)
    out["energy_halt"] = halt_row
    return out


def train_variant(
    variant: str,
    bb: SplitBackbone,
    datasets: dict[str, dict[str, Any]],
    *,
    steps: int,
    batch_size: int,
    rec_lr: float,
    head_lr: float,
    device: torch.device,
    seed: int,
) -> tuple[RecurrentLatentLogicEBM, dict[str, Any]]:
    torch.manual_seed(seed)
    model = RecurrentLatentLogicEBM(
        bb, num_layers=4, num_thoughts=6, use_lora=False, use_step_emb=True
    ).move_to_device(device, rec_dtype=torch.bfloat16)
    model.set_latent_scale(datasets["d4_tr"]["h0"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== Training {variant} (trainable={n_params / 1e6:.2f}M, steps={steps}) ===")

    opt = torch.optim.AdamW(
        model.parameter_groups(rec_lr=rec_lr, head_lr=head_lr, weight_decay=0.01)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-6)

    # Balanced multi-depth mixture: 25% L2_d2, 20% L3_d2, 55% D=4 (32k)
    pool_names = ["l2d2_tr", "l3d2_tr", "d4_tr"]
    pool_probs = [0.25, 0.20, 0.55]

    model.train()
    t0 = time.perf_counter()
    ema_loss, ema_acc = 2.3, 0.1

    for st in range(1, steps + 1):
        u = float(torch.rand(()).item())
        if u < pool_probs[0]:
            ds_name = pool_names[0]
            t_run = int(torch.randint(2, 4, (1,)).item())  # T in {2, 3}
        elif u < pool_probs[0] + pool_probs[1]:
            ds_name = pool_names[1]
            t_run = int(torch.randint(3, 5, (1,)).item())  # T in {3, 4}
        else:
            ds_name = pool_names[2]
            t_run = int(torch.randint(4, 6, (1,)).item())  # T in {4, 5}

        ds = datasets[ds_name]
        n = int(ds["h0"].shape[0])
        idx = torch.randint(0, n, (batch_size,))
        ctx_b = ds["ctx_seq"][idx].to(device)
        mask_b = ds["ctx_mask"][idx].to(device)
        h0_b = ds["h0"][idx].to(device)
        tgt_b = ds["target_ids"][idx].to(device)
        reg_b = ds["reg_targets"][idx].to(device)  # (B, 6, 6)
        chain_b = ds["chain_targets"][idx].to(device)  # (B, 6)
        n_lines_b = ds["num_lines"][idx].to(device)  # (B,)

        traj = model.forward_trajectory(
            bb, ctx_b, h0_b, steps=t_run, ctx_mask=mask_b, return_slot_logits=True
        )

        # CODI-style intermediate latent supervision
        loss_step = torch.zeros((), device=device, dtype=torch.float32)
        for ti in range(t_run):
            sl_ti = traj["slot_logits"][ti].float()  # (B, 6, V)
            if variant == "codi_register":
                # Full 6-slot working memory distillation: (a,b,c,d, rhs, target_t)
                loss_step = loss_step + F.cross_entropy(
                    sl_ti.reshape(-1, sl_ti.shape[-1]), reg_b[:, ti, :].reshape(-1)
                )
            elif variant == "codi_chain":
                # Generic CoT chain distillation into single answer slot Z_t[:, -1]
                loss_step = loss_step + F.cross_entropy(sl_ti[:, -1, :], chain_b[:, ti])
            else:
                raise ValueError(f"Unknown variant: {variant}")
        loss_step = loss_step / float(t_run)

        lg_final = traj["slot_logits"][-1][:, -1, :].float()
        loss_final = F.cross_entropy(lg_final, tgt_b)

        # Fixed-point equilibrium energy: encourage low residual AFTER all lines are executed!
        step_arange = torch.arange(1, t_run + 1, device=device).unsqueeze(0)  # (1, T)
        done_mask = (step_arange > n_lines_b.unsqueeze(1)).float()
        if done_mask.sum() > 0:
            loss_fp = (
                0.05 * (traj["fp_energies"] * done_mask).sum() / done_mask.sum().clamp(min=1.0)
            )
        else:
            loss_fp = 0.02 * traj["fp_energies"][:, -1].mean()

        # Verification energy head: supervise every step so Energy Halt stops right on time!
        loss_ver = torch.zeros((), device=device, dtype=torch.float32)
        for ti in range(t_run):
            with torch.no_grad():
                pred_ti = traj["slot_logits"][ti][:, -1, :].argmax(-1)
                # Penalize both wrong answers AND premature halting before lines finish
                is_bad = ((pred_ti != tgt_b) | ((ti + 1) < n_lines_b)).float()
            loss_ver = loss_ver + F.mse_loss(torch.tanh(traj["verify_energies"][:, ti]), is_bad)
        loss_ver = 0.15 * loss_ver / float(t_run)

        loss = 0.65 * loss_step + 0.35 * loss_final + loss_fp + loss_ver
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        acc = float((lg_final.argmax(-1) == tgt_b).float().mean().detach())
        ema_loss = 0.95 * ema_loss + 0.05 * float(loss_final.detach())
        ema_acc = 0.95 * ema_acc + 0.05 * acc
        if st % max(1, steps // 10) == 0 or st == steps:
            print(
                f"  [{variant} {st:4d}/{steps} {time.perf_counter() - t0:5.1f}s] "
                f"final_ce={ema_loss:.3f} final_acc={ema_acc * 100:.1f}%"
            )

    res_l2d2 = evaluate_codi_ebm(model, bb, datasets["l2d2_ev"], t_list=[1, 2, 3, 4], device=device)
    res_l3d2 = evaluate_codi_ebm(
        model, bb, datasets["l3d2_ev"], t_list=[1, 2, 3, 4, 5], device=device
    )
    res_d4 = evaluate_codi_ebm(
        model, bb, datasets["d4_ev"], t_list=[1, 2, 3, 4, 5, 6, 8], device=device
    )

    print(f"\n--- {variant} EVAL RESULTS (ZERO CoT) ---")
    print(f"  L2_d2 (pure 2-hop): {res_l2d2}")
    print(f"  L3_d2 (3-line d2):  {res_l3d2}")
    print("  Flagship D=4 (N=512):")
    for k, v in res_d4.items():
        print(f"    {k:12s} | {v}")

    return model, {"l2_d2": res_l2d2, "l3_d2": res_l3d2, "d4": res_d4}


def main() -> None:
    parser = argparse.ArgumentParser(description="CODI-Style Latent Distillation + EBM d2/d3/d4")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rec-lr", type=float, default=1.2e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--variants", default="codi_chain,codi_register")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp-tag", default="codi-ebm-d2-d4-breakthrough")
    args = parser.parse_args()

    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.backbone)
    digit_tok_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(10)]

    bb = SplitBackbone.from_config(
        BackboneConfig(name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True),
        device=device,
    )

    print("=== Loading Caches & Building Exact CoT Step Supervision Traces ===")
    c_l2 = torch.load("data/ebm_qwen06b_L22_multihop4v_L2_d2_16k.pt", weights_only=False)["train"]
    p_l2 = [s.direct_prompt for s in generate_pure_d2_4var_samples(16000, num_lines=2, seed=8202)]
    l2d2_tr, l2d2_ev = _attach_traces_and_split(
        c_l2, _parse_multihop_traces(p_l2, digit_tok_ids), n_eval=512
    )

    c_l3 = torch.load("data/ebm_qwen06b_L22_multihop4v_L3_d2_16k.pt", weights_only=False)["train"]
    p_l3 = [s.direct_prompt for s in generate_pure_d2_4var_samples(16000, num_lines=3, seed=8303)]
    l3d2_tr, l3d2_ev = _attach_traces_and_split(
        c_l3, _parse_multihop_traces(p_l3, digit_tok_ids), n_eval=512
    )

    c_d4 = torch.load("data/ebm_qwen06b_L22_multihopD4_32k_direct.pt", weights_only=False)
    p_d4_tr = [ex.prompt for ex in generate_multihop_dataset(32000, difficulty=4, seed=42)]
    p_d4_ev = [ex.prompt for ex in generate_multihop_dataset(512, difficulty=4, seed=1042)]
    d4_tr, _ = _attach_traces_and_split(
        c_d4["train"], _parse_multihop_traces(p_d4_tr, digit_tok_ids), n_eval=0
    )
    d4_ev, _ = _attach_traces_and_split(
        c_d4["eval"], _parse_multihop_traces(p_d4_ev, digit_tok_ids), n_eval=0
    )
    print("  100.0% trace-to-cache alignment verified across all 64,512 samples!")

    datasets = {
        "l2d2_tr": l2d2_tr,
        "l2d2_ev": l2d2_ev,
        "l3d2_tr": l3d2_tr,
        "l3d2_ev": l3d2_ev,
        "d4_tr": d4_tr,
        "d4_ev": d4_ev,
    }

    steps = 4 if args.smoke else args.steps
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    all_results: dict[str, Any] = {
        "config": {
            "backbone": args.backbone,
            "steps": steps,
            "batch_size": args.batch_size,
            "rec_lr": args.rec_lr,
            "head_lr": args.head_lr,
            "seed": args.seed,
        },
        "variants": {},
    }

    best_model = None
    for variant in variants:
        mdl, res = train_variant(
            variant,
            bb,
            datasets,
            steps=steps,
            batch_size=args.batch_size,
            rec_lr=args.rec_lr,
            head_lr=args.head_lr,
            device=device,
            seed=args.seed,
        )
        all_results["variants"][variant] = res
        if variant == "codi_register":
            best_model = mdl

    if not args.smoke:
        out = save_run_metrics("runs", args.exp_tag, all_results)
        if best_model is not None:
            torch.save(best_model.state_dict(), out.parent / "codi_register_ebm.pt")
        print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
