from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pwg.eval.wm_quality import load_wm  # noqa: E402
from pwg.wm.model import sample_next  # noqa: E402
from pwg.wm.sampler import WindowSampler, frames_to_tensor, tensor_to_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/wm_v2/ema_0100000.pt")
    ap.add_argument("--roots", nargs="+", default=["data/pusht_pert_v1", "data/pusht_pert_v2_policy"])
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--near-goal-frac", type=float, default=0.5)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--out", default="results/reader/wm_v2_onestep")
    a = ap.parse_args()
    dev = "cuda"
    model, cfg = load_wm(ROOT / a.ckpt, dev)
    n = cfg["model"]["num_steps_conditioning"]
    rng = np.random.default_rng(0)
    gen = torch.Generator(dev).manual_seed(0)
    F, R, S = [], [], []
    per = a.n // len(a.roots)
    for root in a.roots:
        ws = WindowSampler(ROOT / root, "test", n)
        st = np.load(ROOT / root / "steps.npz")
        s_all = np.repeat(ws.start, ws.length)
        t_all = np.concatenate([np.arange(L) for L in ws.length])
        rows = s_all + t_all + 1
        near = st["coverage"][rows] >= 0.8
        k_near = min(int(per * a.near_goal_frac), int(near.sum()))
        pick = np.concatenate(
            [
                rng.choice(np.flatnonzero(near), k_near, replace=False),
                rng.choice(np.flatnonzero(~near), per - k_near, replace=False),
            ]
        )
        for b0 in range(0, len(pick), 256):
            p = np.sort(pick[b0 : b0 + 256])
            b = ws._gather(s_all[p], t_all[p])
            B = len(p)
            obs = frames_to_tensor(b["obs"].reshape(B * n, 96, 96, 3), dev).reshape(B, n * 3, 96, 96)
            act = torch.from_numpy(b["act"]).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x, _ = sample_next(model, obs, act, steps=a.K, generator=gen)
            F.append(tensor_to_frames(x.float()))
            R.append(b["next"])
            r = rows[p]
            S.append(np.concatenate([st["agent_pos"][r], st["block_pose"][r]], 1).astype(np.float32))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    S = np.concatenate(S)
    np.savez_compressed(f"{out}_wm.npz", frames=np.concatenate(F), states=S)
    np.savez_compressed(f"{out}_real.npz", frames=np.concatenate(R), states=S)
    print(f"wrote {len(S)} paired frames to {out}_{{wm,real}}.npz")


if __name__ == "__main__":
    main()
