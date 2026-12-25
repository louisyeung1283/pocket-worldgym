"""Closed-loop policy rollouts inside the world model, coupled to the real rollouts of run_ground_truth.py."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pwg.reader.coverage import SUCCESS_THRESHOLD, coverage_from_pose  # noqa: E402
from pwg.reader.model import predict_states  # noqa: E402
from pwg.wm.sampler import denorm_xy, frames_to_tensor, norm_xy, tensor_to_frames  # noqa: E402


def load_set(path):
    return list(yaml.safe_load((ROOT / path).read_text())["policies"])


def row_noise(seeds, m, t, shape):
    out = np.empty((len(seeds) * m, *shape), np.float32)
    for i, s in enumerate(seeds):
        for j in range(m):
            out[i * m + j] = np.random.default_rng([int(s), j, t, 7]).standard_normal(shape, dtype=np.float32)
    return torch.from_numpy(out)


@torch.no_grad()
def wm_step(model, win, acts, x0, K):
    x = x0
    b = x.shape[0]
    c = model.cfg.img_channels
    state = None
    for i in range(K):
        t = torch.full((b,), i / K, device=x.device, dtype=x.dtype)
        v, s = model(x, t, win, acts)
        state = s if state is None else state
        x = x + v / K
    if model.cfg.predict_delta:
        x = win[:, -c:] + 2 * x
    return x.clamp(-1, 1), state


def initial_obs(seeds):
    from pwg.eval.rollouts import make_env_fn

    env = make_env_fn(300)()
    fr, ap = [], []
    for s in seeds:
        o, _ = env.reset(seed=int(s))
        fr.append(o["pixels"])
        ap.append(o["agent_pos"])
    env.close()
    return np.stack(fr), np.stack(ap).astype(np.float32)


def rollout(model, reader, pol, seeds, m, H, K, dev, n_ctx):
    B = len(seeds) * m
    f0, a0 = initial_obs(seeds)
    f0, a0 = np.repeat(f0, m, 0), np.repeat(a0, m, 0)
    pol.reset(episode_seeds=[int(s) for s in seeds for _ in range(m)])
    frame = f0
    agent = a0
    win = frames_to_tensor(f0, dev).repeat(1, n_ctx, 1, 1)
    acts = torch.from_numpy(norm_xy(np.repeat(a0[:, None], n_ctx, 1))).to(dev)
    cov = np.zeros((B, H), np.float32)
    done = np.zeros(B, bool)
    last = np.zeros(B, np.float32)
    shape = (3, *f0.shape[1:3])
    for t in range(H):
        a = pol.act({"pixels": frame, "agent_pos": agent})
        acts = torch.cat([acts, torch.from_numpy(norm_xy(a[:, None])).to(dev)], 1)[:, -n_ctx:]
        x0 = row_noise(seeds, m, t, shape).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x, s = wm_step(model, win, acts, x0, K)
        x = x.float()
        win = torch.cat([win[:, 3:], x], 1)
        frame = tensor_to_frames(x)
        agent = denorm_xy(s.float().cpu().numpy()) if s is not None else a
        st = predict_states(reader, frame, dev)
        c = coverage_from_pose(st[:, 2:4], st[:, 4]).astype(np.float32)
        live = ~done
        last[live] = c[live]
        cov[:, t] = last
        done |= c > SUCCESS_THRESHOLD
        if done.all():
            cov[:, t + 1 :] = last[:, None]
            break
    return cov.reshape(len(seeds), m, H)


def combine(args):
    names = [yaml.safe_load((ROOT / p).read_text())["name"] for p in load_set(args.set)]
    rd = Path(args.real_dir)
    idir = Path(args.imag_dir or ROOT / "results/imagined" / Path(args.ckpt).parent.name)
    real = [np.load(rd / f"{n}.npz") for n in names]
    imag = [np.load(idir / f"{n}.npz") for n in names]
    n = min(min(len(r["seeds"]) for r in real), min(len(i["seeds"]) for i in imag))
    seeds = real[0]["seeds"][:n]
    for r, i in zip(real, imag):
        assert np.array_equal(r["seeds"][:n], seeds) and np.array_equal(i["seeds"][:n], seeds)
    np.savez_compressed(
        idir / "real.npz", coverage=np.stack([r["coverage"][:n] for r in real]), seeds=seeds, policies=np.array(names)
    )
    np.savez_compressed(
        idir / "imagined.npz",
        coverage=np.stack([i["coverage"][:n] for i in imag]),
        seeds=seeds,
        policies=np.array(names),
    )
    print(f"combined P={len(names)} N={n} -> {idir}/real.npz, imagined.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--ckpt", default="checkpoints/wm_v2/ema_0100000.pt")
    ap.add_argument("--reader", default="checkpoints/reader_v1/best.pt")
    ap.add_argument("--seeds-config", default="configs/eval_seeds.yaml")
    ap.add_argument("--n-episodes", type=int, default=None)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--batch-seeds", type=int, default=50)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--real-dir", default="results/ground_truth")
    ap.add_argument("--imag-dir", default=None)
    args = ap.parse_args()
    if args.combine:
        return combine(args)

    from pwg.eval.wm_quality import load_wm
    from pwg.policies import PolicyConfig, load_policy
    from pwg.reader.model import load_reader

    dev = torch.device(args.device)
    model, _ = load_wm(ROOT / args.ckpt, dev)
    reader = load_reader(ROOT / args.reader, dev)
    seeds_all = [int(s) for s in yaml.safe_load((ROOT / args.seeds_config).read_text())["eval_seeds"]]
    seeds = seeds_all[: args.n_episodes] if args.n_episodes else seeds_all
    out = Path(args.out_dir or ROOT / "results/imagined" / Path(args.ckpt).parent.name)
    out.mkdir(parents=True, exist_ok=True)
    n_ctx = model.cfg.num_steps_conditioning
    for p in load_set(args.set):
        cfg = PolicyConfig.from_yaml(p)
        cfg.noise_seed = args.noise_seed
        if args.only and cfg.name not in args.only:
            continue
        f = out / f"{cfg.name}.npz"
        if f.exists():
            with np.load(f) as z:
                same_cfg = (
                    len(z["seeds"]) >= len(seeds)
                    and np.array_equal(z["seeds"][: len(seeds)], seeds)
                    and int(z["m"]) == args.m
                    and int(z["K"]) == args.K
                    and z["coverage"].shape[-1] >= args.max_steps
                )
            if same_cfg:
                print(f"[imag] {cfg.name}: done", flush=True)
                continue
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        pol = load_policy(cfg, device=args.device)
        start = time.time()
        covs = []
        for b in range(0, len(seeds), args.batch_seeds):
            covs.append(
                rollout(model, reader, pol, seeds[b : b + args.batch_seeds], args.m, args.max_steps, args.K, dev, n_ctx)
            )
            c = np.concatenate(covs)
            print(
                f"[imag] {cfg.name}: {len(c)}/{len(seeds)} succ {(c.max(-1) > SUCCESS_THRESHOLD).mean():.3f} "
                f"maxcov {c.max(-1).mean():.3f}",
                flush=True,
            )
        cov = np.concatenate(covs)
        np.savez_compressed(f, coverage=cov, seeds=np.asarray(seeds, np.int64), m=args.m, K=args.K)
        end = time.time()
        peak = torch.cuda.max_memory_allocated() / 1024**3 if dev.type == "cuda" else 0.0
        (out / f"{cfg.name}.json").write_text(
            json.dumps(
                {
                    "name": cfg.name,
                    "ckpt": args.ckpt,
                    "n": len(seeds),
                    "m": args.m,
                    "K": args.K,
                    "success_rate": float((cov.max(-1) > SUCCESS_THRESHOLD).mean()),
                    "mean_max_coverage": float(cov.max(-1).mean()),
                    "wall_s": end - start,
                    "peak_vram_gb": peak,
                },
                indent=1,
            )
        )
        del pol


if __name__ == "__main__":
    main()
