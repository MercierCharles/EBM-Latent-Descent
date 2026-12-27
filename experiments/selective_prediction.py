"""Selective prediction / abstention eval using EBM energy + Coda confidence.

Measures whether the EBM energy score E(ctx, h_K) and/or Coda confidence can
detect errors, enabling accurate abstention or adaptive CoT fallback routing.

Usage:
    HIP_VISIBLE_DEVICES=0 uv run --no-sync python experiments/selective_prediction.py \
        --cache data/ebm_qwen06b_L22_multihopD4_8k_steps.pt \
        --checkpoint runs/<run_dir>/ebm.pt \
        --k 4 --eps 0.8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.methods.ebm import EnergyBasedLatentModule
from latent_posttrain.pipelines.common import decode_from_core_seq
from latent_posttrain.pipelines.ebm_descent import _extract_ctx_inputs
from latent_posttrain.pipelines.flow_distill import pick_device


def compute_ece(confidences: list[float], correctness: list[int], num_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        idxs = [
            i
            for i, c in enumerate(confidences)
            if (lo <= c <= hi if b == num_bins - 1 else lo <= c < hi)
        ]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(correctness[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return ece


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", default=None, help="Path to trained EBM state_dict")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--eps", type=float, default=0.8)
    parser.add_argument("--step-size", type=float, default=0.2)
    parser.add_argument("--ebm-d-model", type=int, default=512)
    parser.add_argument("--ebm-ctx-layers", type=int, default=2)
    parser.add_argument("--ebm-score-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = pick_device()
    b_cfg = BackboneConfig(
        name=args.backbone,
        prelude_layers=args.prelude_layers,
        core_layers=args.core_layers,
        freeze_backbone=True,
    )
    backbone = SplitBackbone.from_config(b_cfg, device=device)

    cached = torch.load(args.cache, weights_only=False)
    eval_data = cached["eval"]
    n = int(eval_data["h0"].shape[0])

    m_cfg = MethodConfig(name="ebm", steps=args.k)
    m_cfg.ebm_d_model = args.ebm_d_model
    m_cfg.ebm_ctx_layers = args.ebm_ctx_layers
    m_cfg.ebm_score_layers = args.ebm_score_layers
    m_cfg.ebm_step_size = args.step_size

    ebm = EnergyBasedLatentModule(backbone.hidden_size, m_cfg).to(
        device=device, dtype=torch.float32
    )
    if args.checkpoint:
        sd = torch.load(args.checkpoint, weights_only=True, map_location=device)
        ebm.load_state_dict(sd)
        print(f"Loaded EBM checkpoint from {args.checkpoint}")
    else:
        print("WARNING: no checkpoint provided, using random init EBM")
    ebm.eval()

    # Calibrate latent scale from eval h0.
    ebm.set_latent_scale(eval_data["h0"])

    eff_bs = args.batch_size
    all_energy_k0: list[float] = []
    all_energy_k: list[float] = []
    all_energy_drop: list[float] = []
    all_conf_k0: list[float] = []
    all_conf_k: list[float] = []
    all_correct_k0: list[int] = []
    all_correct_k: list[int] = []

    for start in range(0, n, eff_bs):
        end = min(start + eff_bs, n)
        idx = torch.arange(start, end)
        ctx_b, mask_b = _extract_ctx_inputs(eval_data, idx, ctx_mode="core", device=device)
        h0_b = eval_data["h0"][start:end].to(device)
        h_seq_b = eval_data["h_seq"][start:end].to(device)
        tgt_b = eval_data["target_ids"][start:end].to(device)
        attn_b = None if backbone.is_tiny else eval_data["ctx_mask"][start:end].to(device)

        ctx_mem, ctx_pool = ebm.encode_context(ctx_b, ctx_mask=mask_b)

        # Energy at K=0 (h0) and after K descent steps.
        e_k0 = ebm.energy_from_mem(ctx_mem, ctx_pool, h0_b, ctx_mask=mask_b)
        h_k, diag = ebm.refine_from_mem(
            ctx_mem,
            ctx_pool,
            h0_b,
            steps=args.k,
            step_size=args.step_size,
            epsilon=args.eps,
            relative_eps=True,
            ctx_mask=mask_b,
            create_graph=False,
        )
        e_k = ebm.energy_from_mem(ctx_mem, ctx_pool, h_k, ctx_mask=mask_b)

        # Decode at K=0 and K.
        logits_k0 = decode_from_core_seq(backbone, h_seq_b, h0_b, attention_mask=attn_b).float()
        logits_k = decode_from_core_seq(backbone, h_seq_b, h_k, attention_mask=attn_b).float()

        probs_k0 = torch.softmax(logits_k0, dim=-1)
        probs_k = torch.softmax(logits_k, dim=-1)
        conf_k0, pred_k0 = probs_k0.max(dim=-1)
        conf_k, pred_k = probs_k.max(dim=-1)

        all_energy_k0.extend(e_k0.float().cpu().tolist())
        all_energy_k.extend(e_k.float().cpu().tolist())
        all_energy_drop.extend((e_k0 - e_k).float().cpu().tolist())
        all_conf_k0.extend(conf_k0.cpu().tolist())
        all_conf_k.extend(conf_k.cpu().tolist())
        all_correct_k0.extend((pred_k0 == tgt_b).to(torch.int64).cpu().tolist())
        all_correct_k.extend((pred_k == tgt_b).to(torch.int64).cpu().tolist())

    n_total = len(all_correct_k)
    acc_k0 = sum(all_correct_k0) / n_total
    acc_k = sum(all_correct_k) / n_total
    ece_k0 = compute_ece(all_conf_k0, all_correct_k0)
    ece_k = compute_ece(all_conf_k, all_correct_k)

    print(f"\n=== Selective Prediction Results (N={n_total}, K={args.k}, eps={args.eps}) ===")
    print(f"K=0: acc={acc_k0:.4f} ece={ece_k0:.4f}")
    print(f"K={args.k}: acc={acc_k:.4f} ece={ece_k:.4f}")

    # Accuracy-coverage curves for different abstention signals.
    def accuracy_coverage(scores: list[float], correct: list[int], *, lower_is_better: bool):
        """Sort by score, progressively abstain, report acc vs coverage."""
        paired = sorted(
            zip(scores, correct, strict=True), key=lambda x: x[0], reverse=lower_is_better
        )
        total = len(paired)
        rows = []
        for coverage_pct in [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]:
            keep = max(1, int(total * coverage_pct / 100))
            kept = paired[:keep]
            acc = sum(c for _, c in kept) / len(kept)
            rows.append({"coverage": coverage_pct / 100, "accuracy": round(acc, 4)})
        return rows

    # Signal 1: Coda confidence at K (lower conf = more likely wrong).
    curve_conf = accuracy_coverage(all_conf_k, all_correct_k, lower_is_better=True)
    # Signal 2: Energy at K (higher energy = more likely wrong).
    curve_energy = accuracy_coverage(all_energy_k, all_correct_k, lower_is_better=False)
    # Signal 3: Energy drop (smaller drop = descent didn't find a good minimum).
    curve_drop = accuracy_coverage(all_energy_drop, all_correct_k, lower_is_better=True)
    # Signal 4: Combined — normalized energy + inverse confidence.
    import statistics

    e_mean = statistics.mean(all_energy_k)
    e_std = statistics.stdev(all_energy_k) or 1.0
    combined = [
        (e - e_mean) / e_std - c for e, c in zip(all_energy_k, all_conf_k, strict=True)
    ]
    curve_combined = accuracy_coverage(combined, all_correct_k, lower_is_better=False)

    print("\n--- Accuracy vs Coverage (abstain on lowest-score samples) ---")
    print(f"{'Coverage':>10s} {'Conf':>8s} {'Energy':>8s} {'Drop':>8s} {'Combined':>10s}")
    for i, cov in enumerate([100, 90, 80, 70, 60, 50, 40, 30, 20, 10]):
        print(
            f"{cov:>9d}% {curve_conf[i]['accuracy']:>8.4f} "
            f"{curve_energy[i]['accuracy']:>8.4f} {curve_drop[i]['accuracy']:>8.4f} "
            f"{curve_combined[i]['accuracy']:>10.4f}"
        )

    # AUROC for error detection (higher = better at ranking errors below correct).
    def error_auroc(scores: list[float], correct: list[int], *, higher_means_error: bool) -> float:
        errors = [s for s, c in zip(scores, correct, strict=True) if c == 0]
        corrects = [s for s, c in zip(scores, correct, strict=True) if c == 1]
        if not errors or not corrects:
            return 0.5
        wins = 0.0
        for es in errors:
            for cs in corrects:
                if higher_means_error:
                    wins += 1.0 if es > cs else (0.5 if es == cs else 0.0)
                else:
                    wins += 1.0 if es < cs else (0.5 if es == cs else 0.0)
        return wins / (len(errors) * len(corrects))

    auroc_conf = error_auroc(all_conf_k, all_correct_k, higher_means_error=False)
    auroc_energy = error_auroc(all_energy_k, all_correct_k, higher_means_error=True)
    auroc_drop = error_auroc(all_energy_drop, all_correct_k, higher_means_error=False)
    auroc_combined = error_auroc(combined, all_correct_k, higher_means_error=True)

    print("\n--- Error Detection AUROC (0.5=random, 1.0=perfect) ---")
    print(f"  Confidence (K={args.k}):  {auroc_conf:.4f}")
    print(f"  Energy E(ctx,h_K):       {auroc_energy:.4f}")
    print(f"  Energy drop (E0-EK):     {auroc_drop:.4f}")
    print(f"  Combined (E - conf):     {auroc_combined:.4f}")

    result = {
        "n": n_total,
        "k": args.k,
        "eps": args.eps,
        "acc_k0": round(acc_k0, 4),
        "acc_k": round(acc_k, 4),
        "ece_k0": round(ece_k0, 4),
        "ece_k": round(ece_k, 4),
        "auroc_conf": round(auroc_conf, 4),
        "auroc_energy": round(auroc_energy, 4),
        "auroc_drop": round(auroc_drop, 4),
        "auroc_combined": round(auroc_combined, 4),
        "curve_conf": curve_conf,
        "curve_energy": curve_energy,
        "curve_drop": curve_drop,
        "curve_combined": curve_combined,
    }

    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nSaved -> {args.output}")

    return result


if __name__ == "__main__":
    main()
