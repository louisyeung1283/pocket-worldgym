import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pwg.eval import analysis as A  # noqa: E402
from pwg.eval import estimators as E  # noqa: E402
from pwg.eval import metrics as M  # noqa: E402


def test_spearman_hand_cases():
    gt = np.array([0.1, 0.2, 0.3, 0.4])
    assert M.spearman(gt * 2, gt)[0] == pytest.approx(1.0)
    assert M.spearman(-gt, gt)[0] == pytest.approx(-1.0)
    assert M.spearman(np.array([1, 2, 4, 3.0]), gt)[0] == pytest.approx(0.8)
    np.testing.assert_allclose(M.spearman(np.stack([gt, -gt]), gt), [1, -1])


def test_pairwise_accuracy_sig_mask_and_ties():
    gt = np.array([0.1, 0.2, 0.3])
    est = np.array([0.2, 0.1, 0.3])
    assert M.pairwise_accuracy(est, gt)[0] == pytest.approx(2 / 3)
    assert M.pairwise_accuracy(est, gt, np.array([False, True, True]))[0] == pytest.approx(1.0)
    assert M.pairwise_accuracy(np.array([0.1, 0.1, 0.3]), gt)[0] == pytest.approx(2.5 / 3)
    assert np.isnan(M.pairwise_accuracy(est, gt, np.zeros(3, bool))[0])


def test_regret_top1_diff_mse():
    gt = np.array([0.5, 0.9, 0.7])
    assert M.regret(np.array([0, 0, 1.0]), gt)[0] == pytest.approx(0.2)
    assert M.regret(gt, gt)[0] == 0 and M.top1(gt, gt)[0] == 1
    assert M.diff_mse(gt + 3, gt)[0] == pytest.approx(0.0)
    assert M.diff_mse(np.array([0.5, 0.9, 0.8]), gt)[0] == pytest.approx((0 + 0.01 + 0.01) / 3)


def test_holm_and_significant_pairs():
    np.testing.assert_array_equal(M.holm(np.array([0.01, 0.04, 0.03, 0.005]), 0.05), [True, False, False, True])
    rng = np.random.default_rng(0)
    base = rng.standard_normal((200, 1))
    y = np.hstack([base, base + 0.3 + 0.1 * rng.standard_normal((200, 1)), base + 1e-3 * rng.standard_normal((200, 1))])
    sig = M.significant_pairs(y)
    np.testing.assert_array_equal(sig, [True, False, True])
    assert M.significant_pairs(y, test="wilcoxon", correction="none")[0]


def test_real_only_diff_mse_curve_matches_monte_carlo():
    rng = np.random.default_rng(1)
    y = rng.standard_normal((100, 4)) + rng.standard_normal((100, 1))
    L = E.draw_subsets(100, 10, 20000, rng)
    mc = M.diff_mse(E.real_only(y, L), y.mean(0)).mean()
    assert mc == pytest.approx(M.real_only_diff_mse_curve(y, [10])[0], rel=0.03)


def test_k_equivalent_and_rollouts_saved():
    kg = np.array([1, 2, 4, 8, 16])
    assert M.k_equivalent(np.log(3), kg, np.log(kg)) == pytest.approx(3.0)
    assert M.k_equivalent(99, kg, np.log(kg)) == np.inf
    assert M.k_equivalent(-1, kg, np.log(kg)) == 1
    assert M.k_equivalent(-np.log(3), kg, -np.log(kg), higher_is_better=False) == pytest.approx(3.0)
    n = 30
    kf = np.arange(1, n + 1)
    s = M.rollouts_saved(1 / 12, 4, kf, 1 / kf, n, higher_is_better=False)
    assert s["ratio"] == pytest.approx(3.0) and s["unreliable"]
    s = M.rollouts_saved(1 / 6, 2, kf, 1 / kf, n, higher_is_better=False)
    assert s["ratio"] == pytest.approx(3.0) and not s["unreliable"]
    assert M.predicted_savings(0.0, 10, 100) == 1.0
    assert M.predicted_savings(0.9, 0, 100) == pytest.approx(1 / (1 - 0.81))


def test_seed_bootstrap_paired_ci_covers_truth():
    rng = np.random.default_rng(2)
    N, B, R = 100, 300, 120
    cover = width_pair = width_naive = 0.0
    for _ in range(R):
        a = rng.standard_normal((N, 1))
        y = np.sqrt(0.8) * a + np.sqrt(0.2) * rng.standard_normal((N, 2)) + np.array([0.0, 0.1])
        idx = A.seed_bootstrap_indices(N, B, rng)
        d = y[idx, 1].mean(1) - y[idx, 0].mean(1)
        lo, hi = np.quantile(d, [0.025, 0.975])
        cover += lo <= 0.1 <= hi
        width_pair += hi - lo
        idx2 = A.seed_bootstrap_indices(N, B, rng)
        dn = y[idx2, 1].mean(1) - y[idx, 0].mean(1)
        width_naive += np.subtract(*np.quantile(dn, [0.975, 0.025]))
    assert 0.88 <= cover / R <= 0.99
    assert width_naive / width_pair > 1.8


def test_bootstrap_recomputes_gt_per_replicate():
    rng = np.random.default_rng(3)
    d = A.synthetic_traces(P=4, N=60, T=40, m=2, rng=3)
    y = E.outcomes_from_traces(d["real"], 40)
    g = E.outcomes_from_traces(d["imagined"], 40)
    boot = A.bootstrap(y, g, [5], 15, 20, rng, kgrid=[1, 5, 60])
    np.testing.assert_allclose(boot["realgrid|60|spearman"], 1.0)
    np.testing.assert_allclose(boot["realgrid|60|diff_mse"], 0.0, atol=1e-20)
    assert boot["wm|-1|diff_mse"].std() > 0
    assert set(boot) >= {"cv_shared_xf|5|pacc", "real|5|pacc", "save|cv_shared_xf|5|diff_mse"}


def test_run_analysis_end_to_end():
    tmp_path = Path(tempfile.mkdtemp(prefix="pwg_analysis_"))
    d = A.synthetic_traces(P=4, N=60, T=60, m=2, rng=0)
    cfg = {
        "outcomes": ["max_coverage", "success"],
        "horizons": [30, 60],
        "ks": [5, 10],
        "bootstrap": {"B": 3, "M": 10},
        "n_draws_point": 50,
        "seed": 0,
    }
    A.run_analysis(
        d["real"],
        d["imagined"],
        cfg,
        tmp_path,
        extra_scores=d["extra_scores"],
        real_repeat_cov=d["real_repeat"],
        log=lambda *a: None,
    )
    for f in ("results.csv", "curves.csv", "savings.csv", "rho_vs_horizon.csv", "diagnostics.json", "results.json"):
        assert (tmp_path / f).stat().st_size > 0
    assert "race_inspired" in (tmp_path / "rho_vs_horizon.csv").read_text()
    shutil.rmtree(tmp_path, ignore_errors=True)
