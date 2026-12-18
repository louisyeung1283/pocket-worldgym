import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pwg.eval import estimators as E  # noqa: E402
from pwg.eval import metrics as M  # noqa: E402
from pwg.eval.analysis import diagnostics  # noqa: E402


def gaussian_pop(rng, N=300, P=6, rho=0.8, w=0.5, v=0.3, bias_sd=0.3, sigma=0.45):
    mu = np.linspace(0.2, 0.8, P)
    a = rng.standard_normal((N, 1))
    z = np.sqrt(w) * a + np.sqrt(1 - w) * rng.standard_normal((N, P))
    c = rng.standard_normal((N, 1))
    gl = rho * z + np.sqrt(1 - rho**2) * (np.sqrt(v) * c + np.sqrt(1 - v) * rng.standard_normal((N, P)))
    y = mu + sigma * z
    g = mu + bias_sd * rng.standard_normal(P) + sigma * gl
    return y, g


def test_outcomes_from_traces_prefix_strict_success_and_m_average():
    cov = np.zeros((2, 3, 10))
    cov[0, 0, 4:] = 0.95
    cov[0, 1, 6:] = 0.96
    cov[1, 2, :] = np.linspace(0, 0.9, 10)
    y5 = E.outcomes_from_traces(cov, 5, "max_coverage")
    assert y5.shape == (3, 2)
    assert y5[0, 0] == pytest.approx(0.95) and y5[1, 0] == 0.0
    s = E.outcomes_from_traces(cov, 10, "success")
    assert s[0, 0] == 0.0 and s[1, 0] == 1.0
    assert E.outcomes_from_traces(cov, 6, "success")[1, 0] == 0.0
    assert E.outcomes_from_traces(cov, 7, "success")[1, 0] == 1.0
    cov4 = np.stack([cov, cov * 0.5], 2)
    np.testing.assert_allclose(E.outcomes_from_traces(cov4, 10), 0.75 * E.outcomes_from_traces(cov, 10))
    nan = cov.copy()
    nan[0, 1, 8:] = np.nan
    assert E.outcomes_from_traces(nan, 10, "success")[1, 0] == 1.0


def test_draw_subsets_deterministic_without_replacement():
    a, b = E.draw_subsets(50, 10, 100, 7), E.draw_subsets(50, 10, 100, 7)
    np.testing.assert_array_equal(a, b)
    assert all(len(set(r)) == 10 for r in a)


def test_estimators_unbiased_under_per_policy_wm_bias():
    rng = np.random.default_rng(1)
    y, g = gaussian_pop(rng)
    gt = y.mean(0)
    L = E.draw_subsets(y.shape[0], 12, 20000, rng)
    est = E.estimate_all(y, g, L)
    assert np.abs(est["wm"][0] - gt).max() > 0.1
    for name in ("real", "ppi", "cv_shared_xf"):
        err = est[name] - gt
        se = err.std(0, ddof=1) / np.sqrt(len(err))
        assert np.all(np.abs(err.mean(0)) < 3 * se), (name, err.mean(0) / se)


def test_level_variance_reduction_matches_theory():
    rng = np.random.default_rng(2)
    y, g = gaussian_pop(rng, N=500, P=1, rho=0.9, bias_sd=0.0)
    rho = np.corrcoef(y[:, 0], g[:, 0])[0, 1]
    lam = np.cov(y[:, 0], g[:, 0])[0, 1] / g[:, 0].var(ddof=1)
    L = E.draw_subsets(500, 20, 20000, rng)
    vr = (E.real_only(y, L)[:, 0] - y.mean()).var()
    vc = (E.cv_fixed(y, g, L, lam)[:, 0] - y.mean()).var()
    assert vr / vc == pytest.approx(1 / (1 - rho**2), rel=0.08)


def test_shared_crossfit_ranking_gain_and_savings_match_rho_delta():
    rng = np.random.default_rng(3)
    y, g = gaussian_pop(rng, N=500, P=8, rho=0.9, bias_sd=0.1)
    rd = diagnostics(y, g)["rho_delta_pooled_twoway"]
    gt = y.mean(0)
    k, N = 20, 500
    L = E.draw_subsets(N, k, 8000, rng)
    est = E.estimate_all(y, g, L, ("real", "cv_shared_xf"))
    mr, mh = M.diff_mse(est["real"], gt).mean(), M.diff_mse(est["cv_shared_xf"], gt).mean()
    assert mr / mh == pytest.approx(1 / (1 - rd**2), rel=0.12)
    kf = np.arange(1, N + 1)
    s = M.rollouts_saved(mh, k, kf, M.real_only_diff_mse_curve(y, kf), N, higher_is_better=False)
    assert s["ratio"] == pytest.approx(float(M.predicted_savings(rd, k, N)), rel=0.12)
    assert not s["unreliable"]


def test_per_policy_lambda_worse_than_shared_at_small_k():
    rng = np.random.default_rng(4)
    y, g = gaussian_pop(rng, N=500, P=8, rho=0.6, bias_sd=0.1)
    L = E.draw_subsets(500, 5, 4000, rng)
    est = E.estimate_all(y, g, L, ("cv_shared_xf", "cv_pp_in"))
    gt = y.mean(0)
    assert M.diff_mse(est["cv_shared_xf"], gt).mean() < M.diff_mse(est["cv_pp_in"], gt).mean()
