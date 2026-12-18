"""Real-only, WM-only, PPI and power-tuned control-variate estimators of per-policy value."""

from __future__ import annotations

import numpy as np

SUCCESS_THRESHOLD = 0.95
LAM_CLIP = (0.0, 1.5)
METHODS = ("real", "wm", "ppi", "cv_shared_xf", "cv_shared_in", "cv_pp_in")


def _ffill_nan(cov: np.ndarray) -> np.ndarray:
    if not np.isnan(cov).any():
        return cov
    cov = cov.copy()
    T = cov.shape[-1]
    idx = np.where(np.isnan(cov), 0, np.arange(T))
    np.maximum.accumulate(idx, axis=-1, out=idx)
    out = np.take_along_axis(cov, idx, axis=-1)
    return np.nan_to_num(out, nan=0.0)


def outcomes_from_traces(cov: np.ndarray, horizon: int, kind: str = "max_coverage") -> np.ndarray:
    """cov: [P, N, T] or [P, N, m, T] per-step coverage."""
    cov = _ffill_nan(np.asarray(cov, dtype=np.float64))
    if horizon > cov.shape[-1]:
        raise ValueError(f"horizon {horizon} > trace length {cov.shape[-1]}")
    pre = cov[..., :horizon]
    if kind == "max_coverage":
        o = pre.max(-1)
    elif kind == "success":
        o = (pre > SUCCESS_THRESHOLD).any(-1).astype(np.float64)
    else:
        raise ValueError(kind)
    if o.ndim == 3:
        o = o.mean(-1)
    return np.ascontiguousarray(o.T)


def draw_subsets(n: int, k: int, n_draws: int, rng) -> np.ndarray:
    """(n_draws, k) seed indices, each row a simple random sample without replacement."""
    rng = np.random.default_rng(rng)
    if k > n:
        raise ValueError("k > n")
    return np.argsort(rng.random((n_draws, n)), axis=1)[:, :k]


def gather(x: np.ndarray, L: np.ndarray) -> np.ndarray:
    return x[L]


def _clip(lam):
    return np.clip(lam, *LAM_CLIP)


def lam_per_policy(yL: np.ndarray, gL: np.ndarray) -> np.ndarray:
    yc = yL - yL.mean(1, keepdims=True)
    gc = gL - gL.mean(1, keepdims=True)
    den = (gc * gc).sum(1)
    lam = np.where(den > 1e-12, (yc * gc).sum(1) / np.maximum(den, 1e-12), 0.0)
    return _clip(lam)


def _twoway(x):
    return x - x.mean(1, keepdims=True) - x.mean(2, keepdims=True) + x.mean((1, 2), keepdims=True)


def lam_shared_rank(yL: np.ndarray, gL: np.ndarray) -> np.ndarray:
    """One lambda per draw from seed- and policy-centred least squares."""
    yc, gc = _twoway(yL), _twoway(gL)
    den = (gc * gc).sum((1, 2))
    lam = np.where(den > 1e-12, (yc * gc).sum((1, 2)) / np.maximum(den, 1e-12), 0.0)
    return _clip(lam)[:, None]


def cv_from_subset(yL, gL, gU, lam):
    return yL.mean(1) - lam * (gL.mean(1) - gU)


def crossfit(yL, gL, gU, lamfn):
    """2-fold cross-fit over the (already random) subset order; each fold uses the other fold's lambda."""
    k = yL.shape[1]
    h = k // 2
    if h < 1:
        return cv_from_subset(yL, gL, gU, 0.0), np.zeros((yL.shape[0], 1))
    lA, lB = lamfn(yL[:, :h], gL[:, :h]), lamfn(yL[:, h:], gL[:, h:])
    eA = cv_from_subset(yL[:, :h], gL[:, :h], gU, lB)
    eB = cv_from_subset(yL[:, h:], gL[:, h:], gU, lA)
    return (h * eA + (k - h) * eB) / k, 0.5 * (lA + lB)


def real_only(y, L):
    return y[L].mean(1)


def wm_only(g):
    return g.mean(0)


def ppi(y, g, L):
    return cv_from_subset(y[L], g[L], g.mean(0), 1.0)


def cv_fixed(y, g, L, lam):
    return cv_from_subset(y[L], g[L], g.mean(0), lam)


def cv_shared_crossfit(y, g, L):
    return crossfit(y[L], g[L], g.mean(0), lam_shared_rank)[0]


def cv_shared_insample(y, g, L):
    yL, gL = y[L], g[L]
    return cv_from_subset(yL, gL, g.mean(0), lam_shared_rank(yL, gL))


def cv_per_policy_insample(y, g, L):
    yL, gL = y[L], g[L]
    return cv_from_subset(yL, gL, g.mean(0), lam_per_policy(yL, gL))


def estimate_all(y, g, L, methods=METHODS) -> dict:
    """All methods on the same subsets L."""
    yL, gL = y[L], g[L]
    gU = g.mean(0)
    out = {}
    for m in methods:
        if m == "real":
            out[m] = yL.mean(1)
        elif m == "wm":
            out[m] = np.broadcast_to(gU, (L.shape[0], gU.shape[0]))
        elif m == "ppi":
            out[m] = cv_from_subset(yL, gL, gU, 1.0)
        elif m == "cv_shared_xf":
            out[m] = crossfit(yL, gL, gU, lam_shared_rank)[0]
        elif m == "cv_shared_in":
            out[m] = cv_from_subset(yL, gL, gU, lam_shared_rank(yL, gL))
        elif m == "cv_pp_in":
            out[m] = cv_from_subset(yL, gL, gU, lam_per_policy(yL, gL))
        else:
            raise ValueError(m)
    return out
