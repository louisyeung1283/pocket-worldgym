"""Paired comparison of world models as policy evaluators on a common seed subset (single WM sample each)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pwg.eval.analysis import _corr, _twoway2d  # noqa: E402


def load(d, pols, seeds):
    out = []
    for p in pols:
        z = np.load(Path(d) / f"{p}.npz")
        idx = {s: i for i, s in enumerate(z["seeds"].tolist())}
        out.append(z["coverage"][[idx[s] for s in seeds], 0])
    return np.stack(out, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--set", default="configs/policy_train/policy_set_v1.yaml")
    ap.add_argument("--horizons", default="50,100,200,300")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="results/analysis/wm_compare.json")
    a = ap.parse_args()
    S = yaml.safe_load(open(ROOT / a.set))
    pols = [Path(p).stem for p in S["policies"]]
    common = None
    for d in a.dirs:
        for p in pols:
            s = set(np.load(Path(d) / f"{p}.npz")["seeds"].tolist())
            common = s if common is None else common & s
    seeds = sorted(common)
    R = []
    for p in pols:
        z = np.load(ROOT / "results/ground_truth" / f"{p}.npz")
        idx = {s: i for i, s in enumerate(z["seeds"].tolist())}
        R.append(z["coverage"][[idx[s] for s in seeds]])
    R = np.stack(R, 1)
    G = {Path(d).name: load(d, pols, seeds) for d in a.dirs}
    gt_full = np.stack([np.load(ROOT / "results/ground_truth" / f"{p}.npz")["max_coverage"] for p in pols])
    gt_full = gt_full.mean(1)
    rng = np.random.default_rng(0)
    N = len(seeds)
    bi = rng.integers(0, N, size=(a.boot, N))
    res = {"n_seeds": N, "policies": pols, "by_horizon": {}}
    base = Path(a.dirs[0]).name
    for H in map(int, a.horizons.split(",")):
        y = R[:, :, :H].max(-1)
        row = {}
        for name, g3 in G.items():
            g = g3[:, :, :H].max(-1)
            rd = _corr(_twoway2d(y), _twoway2d(g))
            bs = np.array([_corr(_twoway2d(y[b]), _twoway2d(g[b])) for b in bi])
            gb = G[base][:, :, :H].max(-1)
            dif = np.array(
                [_corr(_twoway2d(y[b]), _twoway2d(g[b])) - _corr(_twoway2d(y[b]), _twoway2d(gb[b])) for b in bi]
            )
            row[name] = {
                "rho_delta": rd,
                "ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                "minus_base": float(rd - _corr(_twoway2d(y), _twoway2d(gb))),
                "minus_base_ci": [float(np.quantile(dif, 0.025)), float(np.quantile(dif, 0.975))],
                "savings_ceiling": float(1 / (1 - rd**2)),
                "rho_seed_mean": float(np.mean([_corr(y[:, p], g[:, p]) for p in range(len(pols))])),
                "bias_mean": float((g.mean(0) - y.mean(0)).mean()),
                "spearman_vs_gt500": float(spearmanr(g.mean(0), gt_full).correlation) if H == 300 else None,
            }
        res["by_horizon"][H] = row
        print(
            f"H={H}: "
            + "  ".join(
                f"{n} {v['rho_delta']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] d={v['minus_base']:+.3f} "
                f"[{v['minus_base_ci'][0]:+.3f},{v['minus_base_ci'][1]:+.3f}]"
                for n, v in row.items()
            )
        )
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
