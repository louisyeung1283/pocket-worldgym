"""Evaluator comparison: point metrics, seed-cluster bootstrap CIs, rollouts saved and diagnostics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from . import estimators as E
from . import metrics as M

RANK_METRICS = ("spearman", "pacc", "regret", "top1", "diff_mse")
HIGHER_BETTER = {"spearman": True, "pacc": True, "regret": False, "top1": True, "diff_mse": False}
HYBRIDS = ("ppi", "cv_shared_xf", "cv_shared_in", "cv_pp_in")
SAVINGS_BASES = ("diff_mse", "pacc", "spearman")


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def _twoway2d(x):
    return x - x.mean(0, keepdims=True) - x.mean(1, keepdims=True) + x.mean()


def diagnostics(y, g, y_repeat=None, g_samples=None, ks=(5, 10, 20, 50, 100)) -> dict:
    """Correlation diagnostics: w, rho_s, rho_Delta, ICC, world-model bias spread and predicted savings."""
    N, P = y.shape
    i, j = M.pair_index(P)
    gt = y.mean(0)
    w = _nanmean([_corr(y[:, a], y[:, b]) for a, b in zip(i, j)])
    rho_s = np.array([_corr(y[:, p], g[:, p]) for p in range(P)])
    rho_delta = _corr(_twoway2d(y), _twoway2d(g))
    D, G = y[:, i] - y[:, j], g[:, i] - g[:, j]
    rho_pairs = np.array([_corr(D[:, c], G[:, c]) for c in range(D.shape[1])])
    order = np.argsort(gt)
    adj = [_corr(y[:, a] - y[:, b], g[:, a] - g[:, b]) for a, b in zip(order[:-1], order[1:])]
    bias = g.mean(0) - gt
    gaps = np.diff(np.sort(gt))
    yc, gc = _twoway2d(y), _twoway2d(g)
    lam_all = float((yc * gc).sum() / max((gc * gc).sum(), 1e-12))
    out = {
        "N": N,
        "P": P,
        "w_seed_shared": w,
        "rho_s_per_policy": rho_s.tolist(),
        "rho_s_mean": _nanmean(rho_s),
        "rho_delta_pooled_twoway": rho_delta,
        "rho_delta_pairs_mean": _nanmean(rho_pairs),
        "rho_delta_adjacent_mean": _nanmean(adj) if adj else float("nan"),
        "lambda_shared_all_seeds": lam_all,
        "wm_bias_per_policy": bias.tolist(),
        "wm_bias_sd_centered": float(np.std(bias - bias.mean(), ddof=1)) if P > 1 else 0.0,
        "gt_min_adjacent_gap": float(gaps.min()) if P > 1 else float("nan"),
        "gt_median_adjacent_gap": float(np.median(gaps)) if P > 1 else float("nan"),
        "predicted_savings": {
            str(k): {
                "rank_rho_delta": float(M.predicted_savings(rho_delta, k, N)),
                "level_rho_s_mean": float(M.predicted_savings(_nanmean(rho_s), k, N)),
            }
            for k in ks
            if k < N
        },
        "predicted_savings_ceiling_k_to_0": float(1 / (1 - rho_delta**2)) if abs(rho_delta) < 1 else float("inf"),
    }
    out["wm_bias_sd_over_min_gap"] = (
        out["wm_bias_sd_centered"] / out["gt_min_adjacent_gap"]
        if P > 1 and out["gt_min_adjacent_gap"] > 0
        else float("nan")
    )
    if y_repeat is not None:
        icc = np.array([_corr(y[:, p], y_repeat[:, p]) for p in range(P)])
        out["icc_per_policy"] = icc.tolist()
        out["icc_mean"] = _nanmean(icc)
        out["icc_delta_twoway"] = _corr(_twoway2d(y), _twoway2d(y_repeat))
        out["rho_delta_cap_sqrt_icc_delta"] = float(np.sqrt(max(out["icc_delta_twoway"], 0)))
    if g_samples is not None and g_samples.shape[-1] >= 2:
        m = g_samples.shape[-1]
        r = np.mean(
            [
                _corr(_twoway2d(g_samples[..., a]), _twoway2d(g_samples[..., b]))
                for a in range(m)
                for b in range(a + 1, m)
            ]
        )
        r1 = _corr(_twoway2d(y), _twoway2d(g_samples[..., 0]))
        out["wm_samples_m"] = int(m)
        out["wm_sample_corr_twoway"] = float(r)
        out["rho_delta_single_sample"] = r1
        out["rho_delta_m_predicted"] = float(r1 * np.sqrt(m / (1 + (m - 1) * r))) if r > -1 / (m - 1) else float("nan")
    return out


def real_kgrid(N: int, n_points: int = 30, ks=()) -> np.ndarray:
    g = np.unique(np.round(np.logspace(0, np.log10(N), n_points)).astype(int))
    return np.unique(np.concatenate([g, np.asarray(ks, int), [N]]))


def _nanmean(x):
    x = np.asarray(x, float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else float("nan")


def _rank_metrics(est, gt, sig) -> dict:
    return {
        "spearman": float(M.spearman(est, gt).mean()),
        "pacc": _nanmean(M.pairwise_accuracy(est, gt, sig)),
        "regret": float(M.regret(est, gt).mean()),
        "top1": float(M.top1(est, gt).mean()),
        "diff_mse": float(M.diff_mse(est, gt).mean()),
    }


def evaluate(y, g, ks, n_draws, rng, methods=E.METHODS, sig=None, sig_cfg=None, extra_scores=None, kgrid=None) -> dict:
    """Flat {key: value} of metrics for one population; keys 'method|k|metric' ('wm'/extras use k=-1)."""
    rng = np.random.default_rng(rng)
    N, P = y.shape
    gt = y.mean(0)
    if sig is None:
        sig = M.significant_pairs(y, **(sig_cfg or {}))
    out = {"n_sig_pairs|-1|count": float(sig.sum())}
    for nm, v in _rank_metrics(g.mean(0), gt, sig).items():
        out[f"wm|-1|{nm}"] = v
    for name, s in (extra_scores or {}).items():
        s = np.asarray(s, float)
        out[f"{name}|-1|spearman"] = float(M.spearman(s, gt)[0])
        out[f"{name}|-1|pacc"] = float(M.pairwise_accuracy(s, gt, sig)[0])
        out[f"{name}|-1|regret"] = float(M.regret(s, gt)[0])
        out[f"{name}|-1|top1"] = float(M.top1(s, gt)[0])
    meths = [m for m in methods if m != "wm"]
    for k in ks:
        if k > N:
            continue
        L = E.draw_subsets(N, k, n_draws, rng)
        ests = E.estimate_all(y, g, L, meths)
        for m, est in ests.items():
            for nm, v in _rank_metrics(est, gt, sig).items():
                out[f"{m}|{k}|{nm}"] = v
    kgrid = real_kgrid(N, ks=ks) if kgrid is None else np.asarray(kgrid)
    curves = {b: [] for b in RANK_METRICS}
    for k in kgrid:
        L = E.draw_subsets(N, int(k), n_draws, rng)
        r = _rank_metrics(E.real_only(y, L), gt, sig)
        for b in RANK_METRICS:
            curves[b].append(r[b])
            out[f"realgrid|{int(k)}|{b}"] = r[b]
    kfine = np.arange(1, N + 1)
    mse_fine = M.real_only_diff_mse_curve(y, kfine)
    for k in kgrid:
        out[f"realgrid|{int(k)}|diff_mse_exact"] = float(M.real_only_diff_mse_curve(y, [k])[0])
    for m in meths:
        if m == "real":
            continue
        for k in ks:
            if f"{m}|{k}|diff_mse" not in out:
                continue
            for b in SAVINGS_BASES:
                if b == "diff_mse":
                    s = M.rollouts_saved(out[f"{m}|{k}|diff_mse"], k, kfine, mse_fine, N, higher_is_better=False)
                else:
                    s = M.rollouts_saved(out[f"{m}|{k}|{b}"], k, kgrid, curves[b], N, HIGHER_BETTER[b])
                out[f"save|{m}|{k}|{b}"] = s["ratio"]
                out[f"saveflag|{m}|{k}|{b}"] = float(s["unreliable"])
    return out


def seed_bootstrap_indices(N: int, B: int, rng) -> np.ndarray:
    """(B, N) row indices; one draw of seeds per replicate, shared by all policies and by y and g."""
    return np.random.default_rng(rng).integers(0, N, (B, N))


def bootstrap(
    y, g, ks, B, n_draws, rng, methods=E.METHODS, sig_cfg=None, extra_scores=None, kgrid=None, progress=None
) -> dict:
    """Seed-cluster bootstrap: per replicate resample whole seed rows, recompute GT and sig pairs, rerun evaluate."""
    rng = np.random.default_rng(rng)
    N = y.shape[0]
    idx = seed_bootstrap_indices(N, B, rng)
    reps = []
    for b in range(B):
        yb, gb = y[idx[b]], g[idx[b]]
        reps.append(
            evaluate(yb, gb, ks, n_draws, rng, methods, sig_cfg=sig_cfg, extra_scores=extra_scores, kgrid=kgrid)
        )
        if progress:
            progress(b)
    keys = sorted(set().union(*reps))
    return {kk: np.array([r.get(kk, np.nan) for r in reps]) for kk in keys}


def summarize(point: dict, boot: dict | None, level: float = 0.95, ks=()) -> list[dict]:
    """Rows {key, method, k, metric, point, lo, hi}, plus paired 'hybrid - real' difference rows."""
    a = (1 - level) / 2
    rows = []

    def ci(v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return np.nan, np.nan, 0
        return float(np.quantile(v, a)), float(np.quantile(v, 1 - a)), int(v.size)

    for key, val in point.items():
        parts = key.split("|")
        if parts[0] in ("save", "saveflag"):
            method, k, metric = parts[1], int(parts[2]), f"{parts[0]}_{parts[3]}"
        else:
            method, k, metric = parts[0], int(parts[1]), parts[2]
        lo = hi = np.nan
        nb = 0
        if boot is not None and key in boot:
            lo, hi, nb = ci(boot[key])
        rows.append({"method": method, "k": k, "metric": metric, "point": val, "lo": lo, "hi": hi, "n_boot": nb})
    for m in HYBRIDS:
        for k in ks:
            for metric in RANK_METRICS:
                kh, kr = f"{m}|{k}|{metric}", f"real|{k}|{metric}"
                if kh not in point or kr not in point:
                    continue
                lo = hi = np.nan
                nb = 0
                if boot is not None and kh in boot:
                    lo, hi, nb = ci(boot[kh] - boot[kr])
                rows.append(
                    {
                        "method": f"{m}-minus-real",
                        "k": k,
                        "metric": metric,
                        "point": point[kh] - point[kr],
                        "lo": lo,
                        "hi": hi,
                        "n_boot": nb,
                    }
                )
    return rows


def load_traces(path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def load_extra_scores(path) -> dict:
    p = Path(path)
    if p.suffix == ".json":
        return {k: np.asarray(v, float) for k, v in json.loads(p.read_text()).items()}
    d = np.load(p, allow_pickle=False)
    return {k: np.asarray(d[k], float) for k in d.files if k not in ("policies",)}


def _write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def run_analysis(
    real_cov, imag_cov, cfg: dict, out_dir, extra_scores=None, real_repeat_cov=None, policies=None, log=print
) -> dict:
    """Full pipeline over outcomes x horizons."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    real_cov, imag_cov = np.asarray(real_cov), np.asarray(imag_cov)
    P, N = real_cov.shape[:2]
    if imag_cov.shape[:2] != (P, N):
        raise ValueError(f"imagined shape {imag_cov.shape} vs real {real_cov.shape}")
    if extra_scores:
        for k, v in extra_scores.items():
            if np.asarray(v).shape != (P,):
                raise ValueError(f"extra score {k} has shape {np.shape(v)}, expected ({P},)")
    ks = [int(k) for k in cfg["ks"] if k <= N]
    methods = tuple(cfg.get("methods", E.METHODS))
    sig_cfg = cfg.get("significance", {"alpha": 0.05, "test": "ttest", "correction": "holm"})
    bcfg = cfg.get("bootstrap", {})
    B, Mb = int(bcfg.get("B", 200)), int(bcfg.get("M", 200))
    n_point = int(cfg.get("n_draws_point", 2000))
    kgrid = real_kgrid(N, int(cfg.get("real_grid_points", 30)), ks)
    seed = int(cfg.get("seed", 0))
    all_rows, curve_rows, save_rows, rho_rows, diag_all, res_json = [], [], [], [], {}, {}
    for oi, outcome in enumerate(cfg["outcomes"]):
        for hi_, H in enumerate(cfg["horizons"]):
            tag = f"{outcome}_H{H}"
            y = E.outcomes_from_traces(real_cov, H, outcome)
            g = E.outcomes_from_traces(imag_cov, H, outcome)
            g_samples = None
            if imag_cov.ndim == 4:
                g_samples = np.stack(
                    [E.outcomes_from_traces(imag_cov[:, :, s], H, outcome) for s in range(imag_cov.shape[2])], -1
                )
            y_rep = None if real_repeat_cov is None else E.outcomes_from_traces(real_repeat_cov, H, outcome)
            diag = diagnostics(y, g, y_rep, g_samples, ks)
            sig = M.significant_pairs(y, **sig_cfg)
            diag["gt"] = y.mean(0).tolist()
            diag["n_sig_pairs"] = int(sig.sum())
            diag["n_pairs"] = int(sig.size)
            diag_all[tag] = diag
            ss = np.random.SeedSequence([seed, oi, hi_])
            s_point, s_boot = ss.spawn(2)
            point = evaluate(y, g, ks, n_point, s_point, methods, sig=sig, extra_scores=extra_scores, kgrid=kgrid)
            boot = None
            if B > 0:
                boot = bootstrap(
                    y, g, ks, B, Mb, s_boot, methods, sig_cfg=sig_cfg, extra_scores=extra_scores, kgrid=kgrid
                )
            rows = summarize(point, boot, ks=ks)
            for r in rows:
                r.update(outcome=outcome, horizon=H)
            all_rows += rows
            rd = {(r["method"], r["k"], r["metric"]): r for r in rows}
            for r in rows:
                if r["metric"] in RANK_METRICS + ("diff_mse_exact",) and not r["method"].endswith("-minus-real"):
                    series = "real_only" if r["method"] == "realgrid" else r["method"]
                    if r["method"] == "real":
                        continue
                    curve_rows.append(
                        {
                            "outcome": outcome,
                            "horizon": H,
                            "series": series,
                            "k": "" if r["k"] < 0 else r["k"],
                            "horizontal": r["k"] < 0,
                            "metric": r["metric"],
                            "value": r["point"],
                            "lo": r["lo"],
                            "hi": r["hi"],
                        }
                    )
            for m in methods:
                if m in ("real", "wm"):
                    continue
                for k in ks:
                    for b in SAVINGS_BASES:
                        r = rd.get((m, k, f"save_{b}"))
                        if r is None:
                            continue
                        save_rows.append(
                            {
                                "outcome": outcome,
                                "horizon": H,
                                "method": m,
                                "k": k,
                                "basis": b,
                                "ratio": r["point"],
                                "lo": r["lo"],
                                "hi": r["hi"],
                                "unreliable_kprime_gt_N3": bool(rd[(m, k, f"saveflag_{b}")]["point"]),
                                "predicted_rho_delta": diag["predicted_savings"].get(str(k), {}).get("rank_rho_delta"),
                            }
                        )
            for m in [x for x in methods if x != "wm"]:
                for k in ks:
                    r = rd.get((m, k, "spearman"))
                    if r:
                        rho_rows.append(
                            {
                                "outcome": outcome,
                                "horizon": H,
                                "method": m,
                                "k": k,
                                "spearman": r["point"],
                                "lo": r["lo"],
                                "hi": r["hi"],
                            }
                        )
            for name in ["wm"] + list(extra_scores or {}):
                r = rd[(name, -1, "spearman")]
                rho_rows.append(
                    {
                        "outcome": outcome,
                        "horizon": H,
                        "method": name,
                        "k": "",
                        "spearman": r["point"],
                        "lo": r["lo"],
                        "hi": r["hi"],
                    }
                )
            res_json[tag] = {"point": point, "diagnostics": diag}
            p = point
            log(
                f"[{tag}] w={diag['w_seed_shared']:.2f} rho_s={diag['rho_s_mean']:.2f} "
                f"rho_D={diag['rho_delta_pooled_twoway']:.2f} sig={diag['n_sig_pairs']}/{diag['n_pairs']} | "
                + " ".join(
                    f"k={k}: real {p.get(f'real|{k}|spearman', np.nan):.3f} hyb {p.get(f'cv_shared_xf|{k}|spearman', np.nan):.3f} "
                    f"save {p.get(f'save|cv_shared_xf|{k}|diff_mse', np.nan):.2f}x (pred {diag['predicted_savings'].get(str(k), {}).get('rank_rho_delta', np.nan):.2f})"
                    for k in ks[:3]
                )
                + f" | WM-only rho {p['wm|-1|spearman']:.3f}"
            )
    fields = ["outcome", "horizon", "method", "k", "metric", "point", "lo", "hi", "n_boot"]
    _write_csv(out_dir / "results.csv", all_rows, fields)
    _write_csv(
        out_dir / "curves.csv",
        curve_rows,
        ["outcome", "horizon", "series", "k", "horizontal", "metric", "value", "lo", "hi"],
    )
    _write_csv(
        out_dir / "savings.csv",
        save_rows,
        [
            "outcome",
            "horizon",
            "method",
            "k",
            "basis",
            "ratio",
            "lo",
            "hi",
            "unreliable_kprime_gt_N3",
            "predicted_rho_delta",
        ],
    )
    _write_csv(out_dir / "rho_vs_horizon.csv", rho_rows, ["outcome", "horizon", "method", "k", "spearman", "lo", "hi"])
    (out_dir / "diagnostics.json").write_text(json.dumps(_jsonable(diag_all), indent=1))
    meta = {
        "config": cfg,
        "P": P,
        "N": N,
        "policies": policies,
        "extra_scores": list(extra_scores or {}),
        "notes": {
            "gt": "mean of real outcome over all N seeds",
            "significance": sig_cfg,
            "savings": "k'/k, k' = smallest paired real-only budget matching the method's metric at k; "
            "diff_mse uses the exact SRS curve on k=1..N, pacc/spearman a Monte Carlo log grid; "
            "unreliable when k' > N/3",
            "ci": f"seed-cluster percentile bootstrap, B={B}, M={Mb} subsets per replicate",
        },
    }
    (out_dir / "results.json").write_text(json.dumps(_jsonable({"meta": meta, "results": res_json}), indent=1))
    return {"rows": all_rows, "savings": save_rows, "diagnostics": diag_all}


def synthetic_traces(
    P=10, N=500, T=300, m=4, rho=0.9, w=0.5, v=0.3, bias_sd=0.15, icc_noise=0.2, wm_sample_noise=0.5, rng=0
) -> dict:
    """Latent-Gaussian coverage traces with CRN seeds, a correlated imperfect WM and per-policy WM bias."""
    rng = np.random.default_rng(rng)
    mu = np.linspace(0.3, 1.6, P) + rng.normal(0, 0.03, P)
    a = rng.standard_normal((N, 1))
    c = rng.standard_normal((N, 1))
    z = np.sqrt(w) * a + np.sqrt(1 - w) * rng.standard_normal((N, P))
    zm = np.sqrt(1 - icc_noise) * z
    z1 = zm + np.sqrt(icc_noise) * rng.standard_normal((N, P))
    z2 = zm + np.sqrt(icc_noise) * rng.standard_normal((N, P))
    b = bias_sd * rng.standard_normal(P)
    tau_seed = rng.uniform(0.2, 1.0, (N, 1))
    t = np.arange(1, T + 1) / T

    def traces(u, tau):
        lvl = norm.cdf(u)[..., None]
        ramp = np.clip(t / tau[..., None], 0, 1) ** 0.7
        cov = lvl * ramp
        hit = cov > 0.95
        first = np.where(hit.any(-1), hit.argmax(-1), T)
        frozen = np.take_along_axis(cov, np.minimum(first, T - 1)[..., None], -1)
        return np.where(np.arange(T) > first[..., None], frozen, cov)

    tau_pol = tau_seed * rng.uniform(0.7, 1.3, (N, P))
    real = traces(mu + z1, tau_pol)
    real_rep = traces(mu + z2, tau_pol)
    wm_common = rho * zm + np.sqrt(max(1 - rho**2 * (1 - icc_noise), 1e-9)) * (
        np.sqrt(v) * c + np.sqrt(1 - v) * rng.standard_normal((N, P))
    )
    imag = []
    for _ in range(m):
        zt = np.sqrt(1 - wm_sample_noise**2 * 0.3) * wm_common + wm_sample_noise * np.sqrt(0.3) * rng.standard_normal(
            (N, P)
        )
        imag.append(traces(mu + b + zt, tau_pol * rng.uniform(0.85, 1.15, (N, P))))
    imag = np.stack(imag, 2)
    true_val = norm.cdf(mu / np.sqrt(2))
    extra = {"action_mse_neg": true_val + rng.normal(0, 0.08, P), "race_inspired": true_val + rng.normal(0, 0.04, P)}
    return {
        "real": real.transpose(1, 0, 2).astype(np.float32),
        "real_repeat": real_rep.transpose(1, 0, 2).astype(np.float32),
        "imagined": imag.transpose(1, 0, 2, 3).astype(np.float32),
        "extra_scores": extra,
        "mu": mu,
        "wm_bias": b,
        "policies": [f"synthetic_{i:02d}" for i in range(P)],
    }
