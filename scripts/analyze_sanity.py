"""Score evaluators on the sanity-knob set (known-direction degradations of diff_m_s0_100k)."""

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pwg.eval import analysis as A  # noqa: E402
from pwg.eval import estimators as E  # noqa: E402
from pwg.eval import metrics as M  # noqa: E402

OUT = ROOT / "results/sanity"
NOISE = ["knob_noise00", "knob_noise05", "knob_noise10", "knob_noise20", "knob_noise40"]


def load():
    with open(ROOT / "configs/policy_train/sanity_set_v1.yaml") as f:
        names = [Path(p).stem for p in yaml.safe_load(f)["policies"]]
    real, imag, succ, base = {}, {}, {}, {}
    for n in names:
        with np.load(OUT / "ground_truth" / f"{n}.npz") as z:
            real[n] = z["max_coverage"].astype(np.float64)
            succ[n] = z["success"].astype(np.float64) if "success" in z else (real[n] > 0.95).astype(float)
        with np.load(OUT / "imagined" / f"{n}.npz") as z:
            imag[n] = z["coverage"][:, 0].max(-1).astype(np.float64)
        with open(ROOT / "results/baselines" / f"{n}_heldout31.json") as f:
            b = json.load(f)["summary"]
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
                "real_mean_maxcov": float(r.mean()),
                "real_ci": [float(lo), float(hi)],
                "real_success": float(succ[n].mean()),
                "wm_mean_maxcov": float(g.mean()),
                "per_seed_corr": float(np.corrcoef(r, g)[0, 1]),
                **base[n],
            }
        )
    rep = {"n_seeds": N, "variants": rows, "subsets": {}}
    for label, sub in [("noise", NOISE), ("all", names)]:
        ii = [names.index(n) for n in sub]
        Y = np.stack([real[names[i]] for i in ii], axis=1)
        G = np.stack([imag[names[i]] for i in ii], axis=1)
        truth = Y.mean(0)
        sig = M.significant_pairs(Y, alpha=0.05, test="ttest", correction="holm")
        ev = {"wm": G.mean(0)}
        for k in base[names[0]]:
            ev[k] = np.array([base[names[i]][k] for i in ii])
        res = {
            "n_variants": len(ii),
            "n_sig_pairs": int(sig.sum()),
            "truth_order": [sub[i] for i in np.argsort(-truth)],
        }
        for k, s in ev.items():
            res[k] = {
                "spearman": float(spearmanr(s, truth).correlation),
                "pairwise_acc_sig": float(M.pairwise_accuracy(s, truth, sig)[0]),
                "ties_all_equal": bool(np.ptp(s) < 1e-9),
            }
        for kk in (10, 20, 50):
            if kk > N:
                continue
            L = E.draw_subsets(N, kk, 500, rng)
            ests = E.estimate_all(Y, G, L, ("real", "cv_shared_xf"))
            res[f"real_k{kk}"] = {
                "spearman": float(np.nanmean(M.spearman(ests["real"], truth))),
                "pairwise_acc_sig": float(np.nanmean(M.pairwise_accuracy(ests["real"], truth, sig))),
            }
            res[f"hybrid_k{kk}"] = {
                "spearman": float(np.nanmean(M.spearman(ests["cv_shared_xf"], truth))),
                "pairwise_acc_sig": float(np.nanmean(M.pairwise_accuracy(ests["cv_shared_xf"], truth, sig))),
            }
        if label == "noise":
            known = -np.arange(len(ii))
            res["known_order_spearman"] = {k: float(spearmanr(s, known).correlation) for k, s in ev.items()}
            res["known_order_spearman"][f"real_{N}"] = float(spearmanr(truth, known).correlation)
        rep["subsets"][label] = res
    OUT.mkdir(parents=True, exist_ok=True)
    clean_rep = A._jsonable(rep)
    (OUT / "sanity.json").write_text(json.dumps(clean_rep, indent=2, allow_nan=False) + "\n")
    with open(OUT / "sanity.csv", "w") as f:
        f.write(
            "policy,real_mean_maxcov,real_lo,real_hi,real_success,wm_mean_maxcov,per_seed_corr,action_mse_neg,race_cumdev\n"
        )
        for r in rows:
            f.write(
                f"{r['policy']},{r['real_mean_maxcov']:.4f},{r['real_ci'][0]:.4f},{r['real_ci'][1]:.4f},{r['real_success']:.3f},"
                f"{r['wm_mean_maxcov']:.4f},{r['per_seed_corr']:.3f},{r['action_mse (neg)']:.2f},{r['race_cumdev']:.4f}\n"
            )
    print(json.dumps(clean_rep, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
