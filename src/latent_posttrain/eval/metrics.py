from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch


def compute_ece(confidences: list[float], correctness: list[int], num_bins: int = 10) -> float:
    """Equal-width Expected Calibration Error (lower is better; kept for comparability)."""
    if not confidences:
        return 0.0
    if len(confidences) != len(correctness):
        raise ValueError("confidences and correctness must have equal length")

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


def compute_adaptive_ece(
    confidences: list[float], correctness: list[int], num_bins: int = 15
) -> float:
    """Equal-mass (quantile) Adaptive ECE (Nixon et al. 2019; avoids skewed-bin bias)."""
    if not confidences:
        return 0.0
    if len(confidences) != len(correctness):
        raise ValueError("confidences and correctness must have equal length")

    n = len(confidences)
    eff_bins = max(1, min(num_bins, n))
    order = sorted(range(n), key=lambda i: confidences[i])
    ece = 0.0
    for b in range(eff_bins):
        s = (b * n) // eff_bins
        e = ((b + 1) * n) // eff_bins
        if e <= s:
            continue
        chunk = order[s:e]
        avg_conf = sum(confidences[i] for i in chunk) / len(chunk)
        avg_acc = sum(correctness[i] for i in chunk) / len(chunk)
        ece += (len(chunk) / n) * abs(avg_acc - avg_conf)
    return ece


def compute_brier_score(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """Multi-class Brier score (strictly proper scoring rule; 0 = perfect, lower is better)."""
    probs_f = probs.detach().float()
    tgt = targets.detach().to(device=probs_f.device, dtype=torch.long)
    one_hot = torch.nn.functional.one_hot(tgt, num_classes=probs_f.shape[-1]).float()
    return float((probs_f - one_hot).pow(2).sum(dim=-1).mean().item())


def compute_auroc(scores: list[float], labels: list[int]) -> float:
    """Exact rank-based binary AUROC (handles ties via average ranks)."""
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


def compute_calibration_suite(
    logits: torch.Tensor,
    targets: list[int] | torch.Tensor,
    *,
    num_bins: int = 15,
) -> dict[str, float]:
    """Compute strictly-proper & adaptive calibration metrics: acc, nll, brier, adaptive_ece."""
    lg = logits.detach().float().cpu()
    tgt = (
        targets.detach().long().cpu()
        if isinstance(targets, torch.Tensor)
        else torch.tensor(targets, dtype=torch.long)
    )
    probs = torch.softmax(lg, dim=-1)
    confs, preds = probs.max(dim=-1)
    corrs = (preds == tgt).to(torch.int64).tolist()
    conf_list = confs.tolist()
    nll = float(torch.nn.functional.cross_entropy(lg, tgt).item())
    brier = compute_brier_score(probs, tgt)
    ece = compute_ece(conf_list, corrs, num_bins=10)
    a_ece = compute_adaptive_ece(conf_list, corrs, num_bins=num_bins)
    auroc = compute_auroc(conf_list, corrs)
    return {
        "acc": round(sum(corrs) / max(len(corrs), 1), 4),
        "ce": round(nll, 4),
        "brier": round(brier, 4),
        "adaptive_ece": round(a_ece, 4),
        "ece": round(ece, 4),
        "auroc": round(auroc, 4),
    }


def wilson_ci_95(num_correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval `(low, high)` for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = num_correct / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def mcnemar_exact_p(corr_a: list[int], corr_b: list[int]) -> dict[str, float | int]:
    """Exact two-sided McNemar binomial test on paired binary per-item correctness."""
    if len(corr_a) != len(corr_b):
        raise ValueError("corr_a and corr_b must have equal length")
    b_only = sum(1 for a, b in zip(corr_a, corr_b, strict=True) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(corr_a, corr_b, strict=True) if a == 1 and b == 0)
    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        # Exact two-sided binomial tail 2 * sum_{i=0}^k C(n, i) * 0.5^n (lgamma-safe)
        log_half_n = -n_disc * math.log(2.0)
        log_n_fact = math.lgamma(n_disc + 1)
        tail = 0.0
        for i in range(k + 1):
            log_p = log_n_fact - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half_n
            tail += math.exp(log_p)
        p_val = min(1.0, 2.0 * tail)
    # NOTE: never round here. `round(p, 6)` maps every p < 5e-07 to exactly 0.0,
    # and a stored "p = 0" is not a true statement for a discrete exact test.
    # Rounding is a display concern; precision is lost irreversibly if done here.
    return {
        "a_only": a_only,
        "b_only": b_only,
        "n_discordant": n_disc,
        "p_value": p_val,
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(running_max, p * float(m - rank)))
        running_max = val
        adjusted[orig_idx] = round(val, 6)
    return adjusted


def effective_energy_rank(
    energy_matrix: torch.Tensor, *, center_valleys: bool = True
) -> dict[str, float]:
    """Measure algebraic & spectral-entropy effective rank of R rule energies over M valleys.

    Given `E` of shape `(R, M)` or `(B, R, M)`, because `argmax_m(log q0_m - w^T E_{:, m})`
    is invariant to adding a constant across valleys `m`, centering each rule across valleys
    (`E_r - mean_m(E_r)`) isolates the decision-relevant affine subspace (dim <= min(R, M-1)).

    Returns mean over batch of:
      - `effective_rank`: Roy & Vetterli (2007) spectral entropy rank `exp(H(sigma / sum(sigma)))`
      - `numerical_rank_95`: minimum number of singular values explaining >= 95% of variance
      - `top1_variance_frac`: fraction of Frobenius variance captured by the leading singular vector
    """
    e = energy_matrix.detach().float()
    if e.ndim == 2:
        e = e.unsqueeze(0)
    if e.ndim != 3:
        raise ValueError(f"Expected 2D (R, M) or 3D (B, R, M) tensor, got shape {tuple(e.shape)}")
    if center_valleys:
        e = e - e.mean(dim=-1, keepdim=True)
    eff_ranks: list[float] = []
    num_ranks_95: list[float] = []
    top1_fracs: list[float] = []
    for b in range(e.shape[0]):
        s = torch.linalg.svdvals(e[b])
        s_sum = float(s.sum().item())
        s2 = s.pow(2)
        s2_sum = float(s2.sum().item())
        if s_sum <= 1e-12 or s2_sum <= 1e-12:
            eff_ranks.append(0.0)
            num_ranks_95.append(0.0)
            top1_fracs.append(0.0)
            continue
        p = (s / s_sum).clamp(min=1e-12)
        ent = float(-(p * p.log()).sum().item())
        eff_ranks.append(math.exp(ent))
        cum_var = torch.cumsum(s2 / s2_sum, dim=0)
        r95 = int((cum_var < 0.95).sum().item()) + 1
        num_ranks_95.append(float(min(r95, len(s))))
        top1_fracs.append(float((s2[0] / s2_sum).item()))
    n = max(1, len(eff_ranks))
    return {
        "effective_rank": round(sum(eff_ranks) / n, 4),
        "numerical_rank_95": round(sum(num_ranks_95) / n, 4),
        "top1_variance_frac": round(sum(top1_fracs) / n, 4),
    }


def token_accuracy_and_confidence(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
) -> tuple[float, float, float]:
    """Return (accuracy, mean_confidence, ece) over non-ignored positions."""
    shift_logits = logits[:, :-1, :].detach().float()
    shift_labels = labels[:, 1:].detach()
    mask = shift_labels != ignore_index
    if not mask.any():
        return 0.0, 0.0, 0.0

    probs = torch.softmax(shift_logits[mask], dim=-1)
    confs, preds = probs.max(dim=-1)
    correct = (preds == shift_labels[mask]).to(torch.int64)
    conf_list = confs.cpu().tolist()
    corr_list = correct.cpu().tolist()
    acc = sum(corr_list) / len(corr_list)
    mean_conf = sum(conf_list) / len(conf_list)
    ece = compute_ece(conf_list, corr_list)
    return acc, mean_conf, ece


def git_short_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "uncommitted"


def save_run_metrics(
    output_dir: str | Path,
    exp_name: str,
    payload: dict[str, Any],
) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(output_dir) / f"{stamp}-{exp_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": stamp,
        "git_commit": git_short_commit(),
        **payload,
    }
    out_file = run_dir / "metrics.json"
    out_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return out_file
