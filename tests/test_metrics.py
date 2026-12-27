from __future__ import annotations

import pytest
import torch

from latent_posttrain.eval.metrics import (
    compute_adaptive_ece,
    compute_auroc,
    compute_brier_score,
    compute_calibration_suite,
    mcnemar_exact_p,
    wilson_ci_95,
)


def test_adaptive_ece_brier_and_calibration_suite() -> None:
    # 1. Near-perfect sharp predictions -> acc=1, brier~0, adaptive_ece~0
    logits_perf = torch.tensor([[10.0, -10.0, -10.0], [-10.0, 10.0, -10.0], [-10.0, -10.0, 10.0]])
    targets = [0, 1, 2]
    suite = compute_calibration_suite(logits_perf, targets, num_bins=3)
    assert suite["acc"] == 1.0
    assert suite["brier"] < 1e-4
    assert suite["adaptive_ece"] < 1e-4
    assert suite["ce"] < 1e-3

    # 2. Uniform 4-class predictions -> exact Brier = (0.75^2 + 3*0.25^2) = 0.75
    probs_unif = torch.full((8, 4), 0.25)
    tgt_unif = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    assert abs(compute_brier_score(probs_unif, tgt_unif) - 0.75) < 1e-6

    # 3. Overconfident wrong predictions must have strictly worse adaptive ECE & Brier
    confs_good = [0.9, 0.9, 0.5, 0.5]
    corrs_good = [1, 1, 1, 0]
    confs_bad = [0.99, 0.99, 0.99, 0.99]
    corrs_bad = [1, 0, 0, 0]
    assert compute_adaptive_ece(confs_good, corrs_good, num_bins=2) < compute_adaptive_ece(
        confs_bad, corrs_bad, num_bins=2
    )

    # 4. Exact AUROC with ties
    assert abs(compute_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) - 1.0) < 1e-6
    assert abs(compute_auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) - 0.5) < 1e-6

    # 5. Wilson 95% CI & exact paired McNemar test
    lo, hi = wilson_ci_95(500, 1000)
    assert 0.46 < lo < 0.48 and 0.52 < hi < 0.54
    mc_eq = mcnemar_exact_p([1, 0, 1, 0], [1, 0, 1, 0])
    assert mc_eq["p_value"] == 1.0 and mc_eq["n_discordant"] == 0
    mc_sig = mcnemar_exact_p([1] * 25 + [0] * 5, [0] * 25 + [0] * 5)
    assert mc_sig["a_only"] == 25 and mc_sig["b_only"] == 0 and mc_sig["p_value"] < 1e-6


def test_mcnemar_exact_p_never_reports_zero() -> None:
    """Guard against a false `p = 0`.

    `round(p, 6)` used to turn p = 1.1e-07 into 0.0, which reads as "p = 0" and is
    never true for a discrete exact test. The stored value must stay strictly positive.
    """
    res = mcnemar_exact_p([1] * 30, [0] * 30)
    assert res["n_discordant"] == 30
    assert res["p_value"] > 0.0
    assert res["p_value"] == pytest.approx(2 * 0.5**30)
