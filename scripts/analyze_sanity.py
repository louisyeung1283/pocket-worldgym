"""Score evaluators on the sanity-knob set (known-direction degradations of diff_m_s0_100k)."""

import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sanity"
NOISE = ["knob_noise00", "knob_noise05", "knob_noise10", "knob_noise20", "knob_noise40"]


def load():
    names = [Path(p).stem for p in yaml.safe_load(open(ROOT / "configs/policy_train/sanity_set_v1.yaml"))["policies"]]
    real, imag, succ, base = {}, {}, {}, {}
    for n in names:
        with np.load(OUT / "ground_truth" / f"{n}.npz") as z:
            real[n] = z["max_coverage"].astype(np.float64)
            succ[n] = z["success"].astype(np.float64) if "success" in z else (real[n] > 0.95).astype(float)
        with np.load(OUT / "imagined" / f"{n}.npz") as z:
            imag[n] = z["coverage"][:, 0].max(-1).astype(np.float64)
        b = json.load(open(ROOT / "results/baselines" / f"{n}_heldout31.json"))["summary"]
        base[n] = {"action_mse (neg)": -b["action_mse_px_common_h"], "race_cumdev": b["cumdev_score_common_h"]}
    N = min(min(len(v) for v in real.values()), min(len(v) for v in imag.values()))
    return (
        names,
        {n: real[n][:N] for n in names},
        {n: imag[n][:N] for n in names},
        {n: succ[n][:N] for n in names},
        base,
        N,
    )


def sig_pairs(Y, rng, B=2000):
    P, N = Y.shape
    idx = rng.integers(0, N, (B, N))
    mb = Y[:, idx].mean(-1)
    out = []
    for i in range(P):
        for j in range(i + 1, P):
            d = mb[i] - mb[j]
            lo, hi = np.quantile(d, [0.025, 0.975])
            if lo > 0 or hi < 0:
                out.append((i, j))
    return out


def pacc(score, truth, pairs):
    if not pairs:
        return float("nan")
    return float(np.mean([np.sign(score[i] - score[j]) == np.sign(truth[i] - truth[j]) for i, j in pairs]))


def main():
    rng = np.random.default_rng(0)
    names, real, imag, succ, base, N = load()
    rows = []
    for n in names:
        r, g = real[n], imag[n]
        bi = rng.integers(0, N, (2000, N))
        lo, hi = np.quantile(r[bi].mean(1), [0.025, 0.975])
        rows.append(
            {
                "policy": n,
                "real_mean_maxcov": r.mean(),
                "real_ci": [lo, hi],
                "real_success": succ[n].mean(),
                "wm_mean_maxcov": g.mean(),
                "per_seed_corr": float(np.corrcoef(r, g)[0, 1]),
                **base[n],
            }
        )
    rep = {"n_seeds": N, "variants": rows, "subsets": {}}
    for label, sub in [("noise", NOISE), ("all", names)]:
        ii = [names.index(n) for n in sub]
        Y = np.stack([real[names[i]] for i in ii])
        G = np.stack([imag[names[i]] for i in ii])
        truth = Y.mean(1)
        pairs = sig_pairs(Y, rng)
        ev = {"wm": G.mean(1)}
        for k in base[names[0]]:
            ev[k] = np.array([base[names[i]][k] for i in ii])
        res = {"n_variants": len(ii), "n_sig_pairs": len(pairs), "truth_order": [sub[i] for i in np.argsort(-truth)]}
        for k, s in ev.items():
            res[k] = {
                "spearman": float(spearmanr(s, truth).correlation),
                "pairwise_acc_sig": pacc(s, truth, pairs),
                "ties_all_equal": bool(np.ptp(s) < 1e-9),
            }
        for kk in (10, 20, 50):
            sp, pa, hy_sp, hy_pa = [], [], [], []
            for _ in range(500):
                L = rng.choice(N, kk, replace=False)
                s = Y[:, L].mean(1)
                h = G.mean(1) + (Y[:, L] - G[:, L]).mean(1)
                sp.append(spearmanr(s, truth).correlation)
                pa.append(pacc(s, truth, pairs))
                hy_sp.append(spearmanr(h, truth).correlation)
                hy_pa.append(pacc(h, truth, pairs))
            res[f"real_k{kk}"] = {"spearman": float(np.nanmean(sp)), "pairwise_acc_sig": float(np.nanmean(pa))}
            res[f"hybrid_k{kk}"] = {"spearman": float(np.nanmean(hy_sp)), "pairwise_acc_sig": float(np.nanmean(hy_pa))}
        if label == "noise":
            known = -np.arange(len(ii))
            res["known_order_spearman"] = {k: float(spearmanr(s, known).correlation) for k, s in ev.items()}
            res["known_order_spearman"]["real_500"] = float(spearmanr(truth, known).correlation)
        rep["subsets"][label] = res
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sanity.json").write_text(json.dumps(rep, indent=2, default=float))
    with open(OUT / "sanity.csv", "w") as f:
        f.write(
            "policy,real_mean_maxcov,real_lo,real_hi,real_success,wm_mean_maxcov,per_seed_corr,action_mse_neg,race_cumdev\n"
        )
        for r in rows:
            f.write(
                f"{r['policy']},{r['real_mean_maxcov']:.4f},{r['real_ci'][0]:.4f},{r['real_ci'][1]:.4f},{r['real_success']:.3f},"
                f"{r['wm_mean_maxcov']:.4f},{r['per_seed_corr']:.3f},{r['action_mse (neg)']:.2f},{r['race_cumdev']:.4f}\n"
            )
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
