"""Ranking metrics against ground truth, significance of GT pairs, and rollouts-saved interpolation."""

from __future__ import annotations

import numpy as np
from scipy import stats


def pair_index(P: int):
    return np.triu_indices(P, 1)


def _2d(x):
    x = np.asarray(x, dtype=np.float64)
    return x[None] if x.ndim == 1 else x


def spearman(est, gt) -> np.ndarray:
    est, gt = _2d(est), _2d(gt)
    re = stats.rankdata(est, axis=1)
    rg = stats.rankdata(np.broadcast_to(gt, est.shape), axis=1)
    re = re - re.mean(1, keepdims=True)
    rg = rg - rg.mean(1, keepdims=True)
    den = np.sqrt((re**2).sum(1) * (rg**2).sum(1))
    return np.where(den > 0, (re * rg).sum(1) / np.where(den > 0, den, 1), 0.0)


def pair_diffs(x):
    x = _2d(x)
    i, j = pair_index(x.shape[1])
    return x[:, i] - x[:, j]


def pairwise_accuracy(est, gt, sig=None) -> np.ndarray:
    """Fraction of (significant) GT pairs ordered correctly; estimate ties count 0.5."""
    de, dg = pair_diffs(est), pair_diffs(gt)
    if sig is None:
        sig = dg != 0
    sig = np.broadcast_to(np.asarray(sig, bool), de.shape)
    corr = np.where(de == 0, 0.5, (np.sign(de) == np.sign(dg)).astype(float))
    n = sig.sum(1)
    return np.where(n > 0, (corr * sig).sum(1) / np.maximum(n, 1), np.nan)


def regret(est, gt) -> np.ndarray:
    est = _2d(est)
    gt = np.broadcast_to(_2d(gt), est.shape)
    return gt.max(1) - gt[np.arange(len(est)), est.argmax(1)]


def top1(est, gt) -> np.ndarray:
    est = _2d(est)
    gt = np.broadcast_to(_2d(gt), est.shape)
    return (est.argmax(1) == gt.argmax(1)).astype(float)


def diff_mse(est, gt) -> np.ndarray:
    """Mean over all pairs of (estimated difference - GT difference)^2."""
    return ((pair_diffs(est) - pair_diffs(gt)) ** 2).mean(1)


def holm(p: np.ndarray, alpha: float) -> np.ndarray:
    p = np.where(np.isnan(np.asarray(p, float)), 1.0, p)
    m = p.size
    order = np.argsort(p)
    ok = p[order] <= alpha / (m - np.arange(m))
    n_rej = m if ok.all() else int(np.argmin(ok))
    rej = np.zeros(m, bool)
    rej[order[:n_rej]] = True
    return rej


def pair_pvalues(y: np.ndarray, test: str = "ttest") -> np.ndarray:
    """Two-sided paired test on per-seed differences y[:, i] - y[:, j], pairs i<j."""
    i, j = pair_index(y.shape[1])
    d = y[:, i] - y[:, j]
    n = d.shape[0]
    if test == "ttest":
        sd = d.std(0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = d.mean(0) / (sd / np.sqrt(n))
            p = 2 * stats.t.sf(np.abs(t), n - 1)
        return np.where(sd > 0, p, np.where(d.mean(0) != 0, 0.0, 1.0))
    if test == "wilcoxon":
        p = np.ones(d.shape[1])
        for c in range(d.shape[1]):
            if np.any(d[:, c] != 0):
                p[c] = stats.wilcoxon(d[:, c], zero_method="wilcox").pvalue
        return p
    raise ValueError(test)


def significant_pairs(y: np.ndarray, alpha: float = 0.05, test: str = "ttest", correction: str = "holm") -> np.ndarray:
    """Bool (npairs,) of GT pairs whose difference is significant on all N real seeds."""
    p = pair_pvalues(y, test)
    if correction == "holm":
        return holm(p, alpha)
    if correction == "none":
        return p <= alpha
    raise ValueError(correction)


def real_only_diff_mse_curve(y: np.ndarray, kgrid) -> np.ndarray:
    """Exact E[diff-MSE] of the paired real-only mean under SRS: mean_pairs S_D^2 * (1/k - 1/N)."""
    n = y.shape[0]
    i, j = pair_index(y.shape[1])
    s2 = (y[:, i] - y[:, j]).var(0, ddof=1).mean()
    k = np.asarray(kgrid, float)
    return s2 * (1.0 / k - 1.0 / n)


def k_equivalent(target: float, kgrid, curve, higher_is_better: bool = True) -> float:
    """Smallest k (log-linear interpolation of the monotone envelope) where curve reaches target; inf if never."""
    kgrid = np.asarray(kgrid, float)
    c = np.asarray(curve, float)
    if not np.isfinite(target):
        return np.nan
    if not higher_is_better:
        c, target = -c, -target
    c = np.maximum.accumulate(c)
    if target <= c[0]:
        return float(kgrid[0])
    if target > c[-1]:
        return np.inf
    j = int(np.searchsorted(c, target))
    y0, y1 = c[j - 1], c[j]
    t = 0.0 if y1 == y0 else (target - y0) / (y1 - y0)
    return float(np.exp(np.log(kgrid[j - 1]) + t * (np.log(kgrid[j]) - np.log(kgrid[j - 1]))))


def rollouts_saved(target: float, k: int, kgrid, curve, n: int, higher_is_better: bool = True) -> dict:
    """k'/k where k' = real-only budget matching `target`; unreliable if k' > n/3 (finite-population cap)."""
    ke = k_equivalent(target, kgrid, curve, higher_is_better)
    return {"k_equiv": ke, "ratio": ke / k, "unreliable": bool(not np.isfinite(ke) or ke > n / 3)}


def predicted_savings(rho, k, n: int):
    """1 / (1 - (1 - k/N) rho^2), the optimal-lambda control-variate saving."""
    f = np.asarray(k, float) / n
    return 1.0 / (1.0 - (1.0 - f) * np.asarray(rho, float) ** 2)
