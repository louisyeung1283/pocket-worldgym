"""Pose-reader training data: sampled Push-T states rendered to 96x96 frames."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import shapely

from pwg.reader.coverage import GOAL, OBS_SIZE, T_COG, cog_from_origin, coverage_from_pose, t_world_vertices

MODES = ("uniform", "near_goal", "rollout", "rollout_goal")
WALL_LO, WALL_HI = 8.0, 504.0
AGENT_R = 15.0


def mode_of_seed(seed: int) -> str:
    r = seed % 10
    if r < 3:
        return "uniform"
    if r < 6:
        return "near_goal"
    if r < 8:
        return "rollout"
    return "rollout_goal"


def block_inside(xy, theta) -> bool:
    v = t_world_vertices(xy, theta).reshape(-1, 2)
    return bool((v >= WALL_LO).all() and (v <= WALL_HI).all())


def origin_from_cog(cog, theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.asarray(cog) - np.array([c * T_COG[0] - s * T_COG[1], s * T_COG[0] + c * T_COG[1]])


def sample_block_uniform(rng):
    while True:
        th = rng.uniform(-np.pi, np.pi)
        xy = origin_from_cog(rng.uniform(WALL_LO + 60, WALL_HI - 60, 2), th)
        if block_inside(xy, th):
            return xy, th


def sample_block_near_goal(rng):
    scale = rng.choice([1.0, 3.0, 8.0, 20.0], p=[0.35, 0.3, 0.2, 0.15])
    th = GOAL[2] + np.deg2rad(rng.normal(0, 1.0 * scale))
    cog = cog_from_origin(GOAL[:2], GOAL[2]) + rng.normal(0, 1.5 * scale, 2)
    return origin_from_cog(cog, th), th


def _t_union(xy, th):
    v = t_world_vertices(xy, th)
    return shapely.union(*[shapely.Polygon(p) for p in v])


def sample_agent(rng, block_xy, block_th, p_contact=0.5):
    """Agent either touching the block (centre 12-22 px from the T) or anywhere not deeply overlapping."""
    T = _t_union(block_xy, block_th)
    cog = cog_from_origin(block_xy, block_th)
    contact = rng.random() < p_contact
    for _ in range(50):
        if contact:
            pts = cog + rng.uniform(-110, 110, (256, 2))
        else:
            pts = rng.uniform(5, 507, (256, 2))
        d = shapely.distance(shapely.points(pts), T)
        ok = (d >= 12) & (d <= 22) if contact else d >= 12
        ok &= (pts >= 5).all(1) & (pts <= 507).all(1)
        idx = np.flatnonzero(ok)
        if len(idx):
            return pts[rng.choice(idx)]
    return rng.uniform(5, 507, 2)


def _read_state(env):
    u = env.unwrapped
    a = np.array(u.agent.position, dtype=np.float64)
    b = np.array(u.block.position, dtype=np.float64)
    return np.array([a[0], a[1], b[0], b[1], float(u.block.angle)])


def gen_chunk(seed: int, n: int = 20):
    """Deterministic chunk of n (frame, state) pairs for one reader seed."""
    from pwg.data.env_utils import make_env, set_state

    rng = np.random.default_rng(seed)
    mode = mode_of_seed(seed)
    env = make_env("pixels", seed=seed)
    frames = np.zeros((n, OBS_SIZE, OBS_SIZE, 3), np.uint8)
    states = np.zeros((n, 5))
    if mode in ("uniform", "near_goal"):
        for i in range(n):
            bxy, bth = sample_block_uniform(rng) if mode == "uniform" else sample_block_near_goal(rng)
            axy = sample_agent(rng, bxy, bth)
            obs, _ = set_state(env, {"agent_xy": axy, "block_xy": bxy, "block_theta": bth})
            frames[i], states[i] = obs, _read_state(env)
    else:
        if mode == "rollout":
            obs, _ = env.reset(seed=seed)
        else:
            bxy, bth = sample_block_near_goal(rng)
            obs, _ = set_state(env, {"agent_xy": sample_agent(rng, bxy, bth, 0.8), "block_xy": bxy, "block_theta": bth})
        gentle = mode == "rollout_goal"
        stride = 1 if gentle else int(rng.integers(1, 4))
        pull, spread, step_sd = (0.15, 30, 12) if gentle else (0.3, 50, 40)
        target = np.array(env.unwrapped.agent.position)
        k = 0
        for t in range(n * stride):
            blk = cog_from_origin(env.unwrapped.block.position, env.unwrapped.block.angle)
            if rng.random() < 0.6:
                target = (1 - pull) * target + pull * (blk + rng.normal(0, spread, 2))
            else:
                target = target + rng.normal(0, step_sd, 2)
            target = np.clip(target, 10, 502)
            obs, *_ = env.step(target.astype(np.float32))
            if (t + 1) % stride == 0:
                frames[k], states[k] = obs, _read_state(env)
                k += 1
    env.close()
    return frames, states, MODES.index(mode)


def _worker(args):
    seed, n = args
    f, s, m = gen_chunk(seed, n)
    return seed, f, s, m


def generate(out_dir, seeds, per_seed: int = 20, workers: int = 12, log=print):
    """Render len(seeds)*per_seed frames with a process pool into out_dir (uint8 memmap + npz labels)."""
    import multiprocessing as mp

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = np.asarray(seeds, dtype=np.int64)
    N = len(seeds) * per_seed
    frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(N, OBS_SIZE, OBS_SIZE, 3))
    states = np.zeros((N, 5))
    mode = np.zeros(N, np.int8)
    seed_of = np.zeros(N, np.int64)
    pos = {int(s): i for i, s in enumerate(seeds)}
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for j, (s, f, st, m) in enumerate(
            pool.imap_unordered(_worker, [(int(s), per_seed) for s in seeds], chunksize=4)
        ):
            i = pos[s] * per_seed
            frames[i : i + per_seed], states[i : i + per_seed] = f, st
            mode[i : i + per_seed], seed_of[i : i + per_seed] = m, s
            if (j + 1) % 500 == 0:
                log(f"[reader-data] {j + 1}/{len(seeds)} seeds, {(j + 1) * per_seed / (time.time() - t0):.0f} frames/s")
    frames.flush()
    cov = coverage_from_pose(states[:, 2:4], states[:, 4])
    np.savez(out / "labels.npz", states=states, coverage=cov, mode=mode, seed=seed_of)
    np.save(out / "seeds_reader.npy", seeds)
    secs = time.time() - t0
    meta = {
        "n": int(N),
        "per_seed": per_seed,
        "seconds": secs,
        "frames_per_s": N / secs,
        "modes": MODES,
        "mode_counts": {MODES[k]: int((mode == k).sum()) for k in range(len(MODES))},
        "coverage_hist": np.histogram(cov, bins=[0, 0.01, 0.5, 0.8, 0.9, 0.95, 1.0001])[0].tolist(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load(data_dir):
    d = Path(data_dir)
    frames = np.load(d / "frames.npy", mmap_mode="r")
    lab = np.load(d / "labels.npz")
    return frames, {k: lab[k] for k in lab.files}


if __name__ == "__main__":
    import argparse

    import yaml

    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(root / "data" / "reader_v1"))
    ap.add_argument("--n-seeds", type=int, default=None, help="default: whole reader_seed_range")
    ap.add_argument("--per-seed", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    lo, hi = yaml.safe_load((root / "configs" / "eval_seeds.yaml").read_text())["reader_seed_range"]
    seeds = np.arange(lo, hi + 1)
    if a.n_seeds:
        seeds = np.concatenate([seeds[: a.n_seeds // 2], seeds[-(a.n_seeds - a.n_seeds // 2) :]])
    print(json.dumps(generate(a.out, seeds, a.per_seed, a.workers), indent=2))
