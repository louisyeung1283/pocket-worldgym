"""Evaluate a pose reader on frames with known true states."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pwg.reader.data import MODES, load  # noqa: E402
from pwg.reader.model import load_reader, pose_metrics, predict_states  # noqa: E402


def calibrate_threshold(pred, true_states) -> dict:
    from pwg.reader.coverage import coverage_from_pose

    t = np.asarray(true_states)
    st = coverage_from_pose(t[:, 2:4], t[:, 4]) > 0.95
    cp = coverage_from_pose(pred[:, 2:4], pred[:, 4])
    taus = np.round(np.arange(0.80, 0.991, 0.005), 3)
    flips = [float(((cp > tau) != st).mean()) for tau in taus]
    k = int(np.argmin(flips))
    return {
        "best_threshold": float(taus[k]),
        "flip_rate_at_best": flips[k],
        "flip_rate_at_0.95": flips[int(np.argmin(np.abs(taus - 0.95)))],
        "true_success_rate": float(st.mean()),
        "pred_success_rate_at_0.95": float((cp > 0.95).mean()),
    }


def evaluate_frames(model, frames, true_states, device="cpu", groups: dict | None = None) -> dict:
    pred = predict_states(model, frames, device)
    res = {"overall": pose_metrics(pred, true_states), "threshold_calibration": calibrate_threshold(pred, true_states)}
    for name, mask in (groups or {}).items():
        if mask.any():
            res[name] = pose_metrics(pred[mask], np.asarray(true_states)[mask])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "reader_v1" / "best.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--npz", help="frames + states npz; default: held-out reader_v1 frames")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "reader_v1"))
    ap.add_argument("--test-seed-min", type=int, default=209000)
    ap.add_argument("--n", type=int, default=0, help="limit number of frames (0 = all)")
    ap.add_argument("--tag", default="real_heldout")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model = load_reader(a.ckpt, dev)
    groups = {}
    if a.npz:
        d = np.load(a.npz)
        frames, states = d["frames"], d["states"]
    else:
        fr, lab = load(a.data_dir)
        idx = np.flatnonzero(lab["seed"] >= a.test_seed_min)
        frames, states = np.asarray(fr[idx]), lab["states"][idx]
        groups = {f"mode={m}": lab["mode"][idx] == k for k, m in enumerate(MODES)}
    if a.n:
        frames, states = frames[: a.n], states[: a.n]
        groups = {k: v[: a.n] for k, v in groups.items()}
    res = evaluate_frames(model, frames, states, dev, groups)
    out = ROOT / "results" / "reader" / f"eval_{Path(a.ckpt).parent.name}_{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    keys = [
        "n",
        "block_px_mean",
        "block_px_p95",
        "angle_deg_mean",
        "agent_px_mean",
        "coverage_abs_mean",
        "coverage_abs_p95",
        "success_flip_rate",
        "false_success_rate",
        "missed_success_rate",
    ]
    print("threshold_calibration", json.dumps(res["threshold_calibration"]))
    for g, r in res.items():
        if g == "threshold_calibration":
            continue
        for s, d in r.items():
            print(f"{g:22s} {s:20s} " + " ".join(f"{k}={d[k]:.4g}" for k in keys if k in d))
    print("wrote", out)


if __name__ == "__main__":
    main()
