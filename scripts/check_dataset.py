"""Load lerobot/pusht (LeRobotDataset v3.0) and assert the facts the project relies on."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPECTED = dict(num_episodes=206, num_frames=25650, fps=10, image_shape=(96, 96, 3), action_dim=2, state_dim=2)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x


def probe_backends() -> dict:
    out = {}
    try:
        core = importlib.import_module("torchcodec._core")
        ok = getattr(core, "ffmpeg_major_version", True) is not None
        out["torchcodec"] = "ok" if ok else "installed, but FFmpeg libraries could not be loaded"
    except Exception as e:  # noqa: BLE001
        out["torchcodec"] = f"unavailable: {type(e).__name__}: {e}"[:300]
    try:
        import av

        out["pyav"] = f"ok (av {av.__version__})"
    except Exception as e:  # noqa: BLE001
        out["pyav"] = f"unavailable: {e}"
    from lerobot.utils.import_utils import get_safe_default_video_backend

    out["lerobot_default"] = get_safe_default_video_backend()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="lerobot/pusht")
    ap.add_argument("--n-decode", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "dataset_check.json"))
    args = ap.parse_args()

    from lerobot.datasets import LeRobotDataset

    backends = probe_backends()
    print("video backends:", backends)

    t0 = time.time()
    ds = LeRobotDataset(args.repo_id)
    load_s = time.time() - t0
    meta = ds.meta
    info = meta.info
    feats = ds.features
    print(
        f"loaded {args.repo_id} in {load_s:.1f}s; codebase_version={info.codebase_version}; backend={ds._video_backend}"
    )
    print("features:")
    for k, v in feats.items():
        print(f"  {k}: {v}")

    ep = meta.episodes
    lengths = np.asarray(ep["length"], dtype=np.int64)
    ep_idx = np.asarray(ep["episode_index"], dtype=np.int64)

    stats = {k: {sk: _jsonable(sv) for sk, sv in v.items()} for k, v in meta.stats.items()}
    print("stats (action / observation.state):")
    for k in ("action", "observation.state"):
        print(
            f"  {k}: "
            + ", ".join(
                f"{sk}={np.round(np.asarray(sv), 3).tolist()}"
                for sk, sv in stats[k].items()
                if sk in ("min", "max", "mean", "std")
            )
        )

    img_key = "observation.image"
    checks = {
        "codebase_version_v3": (info.codebase_version, "v3.0"),
        "num_episodes": (ds.num_episodes, EXPECTED["num_episodes"]),
        "num_frames": (ds.num_frames, EXPECTED["num_frames"]),
        "fps": (ds.fps, EXPECTED["fps"]),
        "image_shape_hwc": (tuple(feats[img_key]["shape"]), EXPECTED["image_shape"]),
        "image_is_video": (feats[img_key]["dtype"], "video"),
        "action_dim": (feats["action"]["shape"][0], EXPECTED["action_dim"]),
        "state_dim": (feats["observation.state"]["shape"][0], EXPECTED["state_dim"]),
        "sum_episode_lengths": (int(lengths.sum()), EXPECTED["num_frames"]),
        "episode_count_in_meta": (len(lengths), EXPECTED["num_episodes"]),
    }
    results = {k: {"got": _jsonable(g), "expected": _jsonable(e), "ok": g == e} for k, (g, e) in checks.items()}
    for k, r in results.items():
        print(f"  [{'OK' if r['ok'] else 'FAIL'}] {k}: got {r['got']} expected {r['expected']}")

    rng = np.random.default_rng(0)
    idxs = sorted({0, ds.num_frames - 1, *rng.integers(0, ds.num_frames, size=max(0, args.n_decode - 2)).tolist()})
    decoded = []
    t0 = time.time()
    for i in idxs:
        s = ds[int(i)]
        img = s[img_key]
        assert img.shape == (3, 96, 96), img.shape
        assert img.dtype == torch.float32 and 0.0 <= float(img.min()) and float(img.max()) <= 1.0
        decoded.append(
            {
                "index": int(i),
                "episode_index": int(s["episode_index"]),
                "frame_index": int(s["frame_index"]),
                "img_shape_chw": list(img.shape),
                "img_mean": round(float(img.mean()), 4),
                "state": _jsonable(s["observation.state"]),
                "action": _jsonable(s["action"]),
                "next.reward": float(s["next.reward"]),
                "next.success": bool(s["next.success"]),
            }
        )
    decode_s = (time.time() - t0) / len(idxs)
    print(f"decoded {len(idxs)} frames, {decode_s * 1000:.1f} ms/frame with backend {ds._video_backend}")
    results["decode_frames"] = {"got": len(decoded), "expected": len(idxs), "ok": True}

    sample_keys = sorted(ds[0].keys())
    has_env_state = any("environment_state" in k for k in feats)
    hf = ds.hf_dataset
    rewards = np.asarray(hf["next.reward"], dtype=np.float32).reshape(-1)
    success = np.asarray(hf["next.success"], dtype=bool).reshape(-1)
    epi = np.asarray(hf["episode_index"], dtype=np.int64).reshape(-1)
    ep_success = np.zeros(len(lengths), dtype=bool)
    ep_max_reward = np.zeros(len(lengths), dtype=np.float32)
    for e in range(len(lengths)):
        m = epi == ep_idx[e]
        ep_success[e] = success[m].any()
        ep_max_reward[e] = rewards[m].max()
    availability = {
        "feature_keys": list(feats.keys()),
        "sample_keys": sample_keys,
        "has_environment_state_or_block_pose": has_env_state,
        "note": (
            "No observation.environment_state / block pose in lerobot/pusht v3.0: only image (video), agent "
            "position (observation.state), action, next.reward, next.done, next.success, indices, task. "
            "next.reward is a coverage-like score (see reward_min_max); next.success is a stored flag "
            "(see episode_success_fraction) and does not match gym_pusht's coverage>0.95 rule, so do not "
            "use it as ground-truth task success."
        ),
        "episode_success_fraction": float(ep_success.mean()),
        "episode_max_reward_mean": float(ep_max_reward.mean()),
        "reward_min_max": [float(rewards.min()), float(rewards.max())],
    }
    print("availability:", {k: v for k, v in availability.items() if k not in ("sample_keys",)})

    all_ok = all(r["ok"] for r in results.values())
    out = {
        "repo_id": args.repo_id,
        "all_ok": all_ok,
        "checks": results,
        "video_backends": backends,
        "video_backend_used": ds._video_backend,
        "decode_ms_per_frame": decode_s * 1000,
        "load_seconds": load_s,
        "info": _jsonable(
            {
                k: getattr(info, k)
                for k in (
                    "codebase_version",
                    "fps",
                    "total_episodes",
                    "total_frames",
                    "total_tasks",
                    "robot_type",
                    "splits",
                )
            }
        ),
        "features": _jsonable(feats),
        "stats": stats,
        "episode_lengths": {
            "episode_index": ep_idx.tolist(),
            "length": lengths.tolist(),
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
            "median": float(np.median(lengths)),
        },
        "episode_success": ep_success.tolist(),
        "decoded_samples": decoded,
        "availability": availability,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}; all_ok={all_ok}")
    failed = [k for k, r in results.items() if not r["ok"]]
    assert not failed, f"dataset checks failed: {failed}"


if __name__ == "__main__":
    main()
