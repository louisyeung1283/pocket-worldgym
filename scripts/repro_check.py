from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"failed: {cmd}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="diff_m_s0_100k")
    ap.add_argument("--set", default="configs/policy_train/policy_set_v1.yaml")
    ap.add_argument("--n-real", type=int, default=50)
    ap.add_argument("--n-imag", type=int, default=50)
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    rep = {"python": py}
    if not a.skip_tests:
        with tempfile.TemporaryDirectory(prefix="pwg_pytest_", dir=ROOT / "results") as bt:
            out = run([py, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider", "--basetemp", bt])
            rep["tests"] = out.strip().splitlines()[-1]
    gt_ref = ROOT / "results/ground_truth" / f"{a.policy}.npz"
    imag_ref = ROOT / "results/imagined/wm_v2" / f"{a.policy}.npz"
    missing = [str(p.relative_to(ROOT)) for p in (gt_ref, imag_ref) if not p.exists()]
    if missing:
        raise SystemExit(
            f"reference rollout files not found: {', '.join(missing)}. "
            "Run scripts/run_ground_truth.py and scripts/run_imagined.py first."
        )
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as td:
        run(
            [
                py,
                "scripts/run_ground_truth.py",
                "--set",
                a.set,
                "--only",
                a.policy,
                "--n-episodes",
                str(a.n_real),
                "--batch",
                str(a.n_real),
                "--out-dir",
                f"{td}/real",
            ]
        )
        new = dict(np.load(Path(td) / "real" / f"{a.policy}.npz"))
        old = dict(np.load(ROOT / "results/ground_truth" / f"{a.policy}.npz"))
        n = len(new["seeds"])
        assert (new["seeds"] == old["seeds"][:n]).all()
        d = np.abs(new["coverage"] - old["coverage"][:n]).max()
        rep["real"] = {
            "episodes": int(n),
            "max_abs_cov_diff": float(d),
            "success_match": bool((new["success"] == old["success"][:n]).all()),
        }
        run(
            [
                py,
                "scripts/run_imagined.py",
                "--set",
                a.set,
                "--only",
                a.policy,
                "--n-episodes",
                str(a.n_imag),
                "--m",
                "2",
                "--batch-seeds",
                str(a.n_imag),
                "--out-dir",
                f"{td}/imag",
            ]
        )
        with np.load(Path(td) / "imag" / f"{a.policy}.npz") as z:
            new = z["coverage"]
        with np.load(imag_ref) as z:
            old = z["coverage"][: a.n_imag, : new.shape[1]]
        rep["imagined"] = {
            "episodes": a.n_imag,
            "m": int(new.shape[1]),
            "max_abs_cov_diff": float(np.abs(new - old).max()),
            "max_cov_new": new[:, 0].max(1).round(4).tolist(),
            "max_cov_stored": old[:, 0].max(1).round(4).tolist(),
        }
    out = ROOT / "results" / "repro_check.json"
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
