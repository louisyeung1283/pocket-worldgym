"""Generate data/pusht_pert_v2_policy (closed-loop VQ-BeT rollouts, CPU)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import yaml  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data_v2_policy.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--torch-threads", type=int, default=None)
    ap.add_argument("--no-split", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for k in ("n_episodes", "workers", "batch_size", "torch_threads"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.workers is None:
        cfg["workers"] = min(int(cfg["workers"]), os.cpu_count() or 1)
    out = Path(args.out) if args.out else ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)

    from pwg.data.dataset import make_splits
    from pwg.data.policy_rollouts import build_batches, generate_policy_data

    excl = set()
    for f in cfg["exclude_seeds_from"]:
        excl |= set(np.load(ROOT / f).tolist())
    batches = build_batches(cfg, excl)
    print(
        f"{sum(len(b) for b in batches)} episodes in {len(batches)} batches of {cfg['batch_size']}; "
        f"workers={cfg['workers']} torch_threads={cfg['torch_threads']}",
        flush=True,
    )
    info = generate_policy_data(cfg, batches, out, cfg["workers"], log=lambda m: print(m, flush=True))
    st = np.load(out / "steps.npz")
    ep = np.load(out / "episodes.npz")
    c = st["coverage"]
    info.update(
        workers=cfg["workers"],
        batch_size=cfg["batch_size"],
        torch_threads=cfg["torch_threads"],
        disk_bytes=sum(f.stat().st_size for f in out.iterdir() if f.is_file()),
        frac_frames_cov_gt_095=float((c > 0.95).mean()),
        frac_frames_cov_gt_08=float((c > 0.8).mean()),
        episode_success_frac=float((ep["success_step"] >= 0).mean()),
        success_by_source={
            n: float((ep["success_step"][ep["source"] == k] >= 0).mean())
            for k, n in enumerate(ep["source_names"])
            if (ep["source"] == k).any()
        },
        success_by_sigma={
            str(s): float((ep["success_step"][ep["sigma"] == s] >= 0).mean()) for s in np.unique(ep["sigma"])
        },
        cov_hist_0_to_1_by_0p1=(np.histogram(c, bins=np.linspace(0, 1, 11))[0] / len(c)).round(4).tolist(),
    )
    print(json.dumps(info, indent=1))
    (out / "gen_info.json").write_text(json.dumps(info, indent=1))
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg))
    if not args.no_split:
        sp = make_splits(out, cfg["split"])
        (out / "splits.json").write_text(json.dumps(sp))
        print({k: len(v) for k, v in sp["episodes"].items()})


if __name__ == "__main__":
    main()
