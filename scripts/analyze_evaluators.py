"""Compare evaluators (real-only, WM-only, PPI / control-variate hybrids, rollout-free scores)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pwg.eval import analysis as A  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "analysis.yaml"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--real")
    ap.add_argument("--imagined")
    ap.add_argument("--extra")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, help="override bootstrap B")
    ap.add_argument("--draws", type=int, help="override bootstrap M (subsets per replicate)")
    ap.add_argument("--wm-samples", type=int, help="use only the first m imagined samples per seed")
    ap.add_argument("--quick", action="store_true", help="B=20, M=50, n_draws_point=300")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("bootstrap", {})
    if args.quick:
        cfg["bootstrap"].update(B=20, M=50)
        cfg["n_draws_point"] = 300
    if args.boot is not None:
        cfg["bootstrap"]["B"] = args.boot
    if args.draws is not None:
        cfg["bootstrap"]["M"] = args.draws
    t0 = time.time()
    if args.synthetic:
        s = cfg.get("synthetic", {})
        d = A.synthetic_traces(
            P=s.get("P", 10),
            N=s.get("N", 500),
            m=s.get("m", 4),
            rho=s.get("rho", 0.9),
            bias_sd=s.get("bias_sd", 0.15),
            rng=cfg.get("seed", 0),
        )
        real, imag, rep, extra, pol = d["real"], d["imagined"], d["real_repeat"], d["extra_scores"], d["policies"]
        out = Path(args.out or ROOT / s.get("out_dir", "results/analysis/synthetic"))
    else:
        paths = cfg.get("paths", {})
        rpath = Path(args.real or ROOT / paths["real"])
        ipath = Path(args.imagined or ROOT / paths["imagined"])
        r, i = A.load_traces(rpath), A.load_traces(ipath)
        real, imag, rep = r["coverage"], i["coverage"], r.get("coverage_repeat")
        if (
            "seeds" in r
            and "seeds" in i
            and not np.array_equal(
                np.asarray(r["seeds"]).reshape(-1)[: real.shape[1]], np.asarray(i["seeds"]).reshape(-1)[: imag.shape[1]]
            )
        ):
            raise SystemExit("real and imagined seed lists differ: CRN pairing would be broken")
        pol = [str(p) for p in r["policies"]] if "policies" in r else None
        if pol is not None and "policies" in i and [str(p) for p in i["policies"]] != pol:
            raise SystemExit("real and imagined policy orders differ")
        ep = args.extra or paths.get("extra_scores")
        extra = A.load_extra_scores(ROOT / ep if not Path(ep).is_absolute() else ep) if ep else None
        out = Path(args.out or ROOT / paths.get("out_dir", "results/analysis"))
    if args.wm_samples and imag.ndim == 4:
        imag = imag[:, :, : args.wm_samples]
    A.run_analysis(real, imag, cfg, out, extra_scores=extra, real_repeat_cov=rep, policies=pol)
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
