from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from pwg.data.dataset import PushTPertDataset, open_frames  # noqa: E402
from pwg.data.env_utils import make_env, set_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "pusht_pert_v1"))
    ap.add_argument("--n-verify", type=int, default=12)
    args = ap.parse_args()
    root = Path(args.root)
    ep = np.load(root / "episodes.npz")
    st = np.load(root / "steps.npz")
    fr = open_frames(root)
    fit = np.load(root / "demo_fit.npz")
    names = list(ep["source_names"])
    rep = {"sources": {}}
    for k, n in enumerate(names):
        m = ep["source"] == k
        idx = np.where(m)[0]
        cmax = np.array(
            [st["coverage"][ep["obs_from"][i] : ep["obs_from"][i] + ep["length"][i] + 1].max() for i in idx]
        )
        rep["sources"][n] = dict(
            episodes=int(m.sum()),
            transitions=int(ep["length"][m].sum()),
            frames_incl_final=int((ep["length"][m] + 1).sum()),
            cov_max_median=float(np.median(cmax)),
            success_frac=float((cmax > 0.95).mean()),
        )
        if n == "gauss":
            rep["sources"][n]["by_sigma"] = {
                str(s): dict(
                    episodes=int((m & (ep["sigma"] == s)).sum()),
                    success_frac=float((cmax[ep["sigma"][idx] == s] > 0.95).mean()),
                    cov_max_median=float(np.median(cmax[ep["sigma"][idx] == s])),
                )
                for s in np.unique(ep["sigma"][m])
            }
    rep["total"] = dict(episodes=int(len(ep["length"])), transitions=int(ep["length"].sum()), frames=int(fr.shape[0]))
    rep["disk_bytes"] = sum(f.stat().st_size for f in root.iterdir() if f.is_file())

    rng = np.random.default_rng(0)
    env = make_env("pixels_agent_pos")
    ok = []
    for i in rng.choice(len(ep["length"]), size=args.n_verify, replace=False):
        s, T = int(ep["obs_from"][i]), int(ep["length"][i])
        if ep["reset_seed"][i] >= 0:
            obs, _ = env.reset(seed=int(ep["reset_seed"][i]))
        else:
            d = int(ep["demo_id"][i])
            obs, _ = set_state(
                env, dict(agent_xy=fit["state0"][d], block_xy=fit["pose"][d, :2], block_theta=fit["pose"][d, 2])
            )
        good = True
        for t in range(T):
            good &= np.array_equal(obs["pixels"], fr[s + t])
            obs, _, _, _, info = env.step(st["action"][s + t])
            good &= abs(info["coverage"] - st["coverage"][s + t + 1]) < 1e-5
        good &= np.array_equal(obs["pixels"], fr[s + T])
        ok.append(bool(good))
    rep["pixel_obs_equal"] = dict(n=len(ok), all_equal=all(ok))

    sp = json.loads((root / "splits.json").read_text())
    rep["splits"] = {
        k: dict(
            episodes=len(v),
            transitions=int(ep["length"][v].sum()),
            demo_ids=len(sp["demo_ids"][k]),
            reset_seeds=len(sp["reset_seeds"][k]),
        )
        for k, v in sp["episodes"].items()
    }
    ev = set(yaml.safe_load((ROOT / "configs" / "eval_seeds.yaml").read_text())["eval_seeds"])
    seeds = np.load(root / "seeds.npy")
    rep["seeds"] = dict(
        n=int(len(seeds)), min=int(seeds.min()), max=int(seeds.max()), disjoint_from_eval=ev.isdisjoint(seeds.tolist())
    )

    ds = PushTPertDataset(root, split="train")
    t0 = time.time()
    for j in rng.integers(0, len(ds), 2000):
        ds[int(j)]
    rep["loader_random_access_samples_per_s"] = 2000 / (time.time() - t0)

    tiles = []
    for n in names:
        i = int(np.where(ep["source"] == names.index(n))[0][3])
        s, T = int(ep["obs_from"][i]), int(ep["length"][i])
        tiles.append(np.concatenate([fr[s + t] for t in np.linspace(0, T, 8).astype(int)], 1))
    cv2.imwrite(
        str(root / "montage.png"),
        cv2.resize(np.concatenate(tiles, 0), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)[..., ::-1],
    )
    (root / "check_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    assert rep["pixel_obs_equal"]["all_equal"] and rep["seeds"]["disjoint_from_eval"]


if __name__ == "__main__":
    main()
