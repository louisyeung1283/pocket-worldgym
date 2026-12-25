"""Perturbation-dataset generator (demo replays + perturbations + scripted random-start pusher)."""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from pwg.reader.coverage import GOAL, cog_from_origin

SOURCES = ["exact", "gauss", "offset", "randseg", "scripted"]
FRAME_SHAPE = (96, 96, 3)


def _rng(master_seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng([int(master_seed), *[int(k) for k in keys]])


def build_specs(
    cfg: dict, demo_lens: np.ndarray, fit_pose: np.ndarray, demo_state0: np.ndarray, demo_ids=None
) -> list[dict]:
    """fit_pose: (E, 3) block (x, y, theta); demo_state0: (E, 2) agent xy at frame 0."""
    ms, src, cap = cfg["master_seed"], cfg["sources"], cfg["max_len"]
    rng = _rng(ms, 1)
    demo_ids = np.arange(len(demo_lens)) if demo_ids is None else np.asarray(demo_ids)
    specs = []

    def add(source, demo_id, params, length, reset_seed=-1, init=None):
        specs.append(
            dict(
                idx=len(specs),
                source=source,
                demo_id=int(demo_id),
                reset_seed=int(reset_seed),
                params=params,
                length=int(min(length, cap)),
                init=init,
            )
        )

    def init_of(e):
        return dict(
            agent_xy=demo_state0[e].tolist(),
            block_xy=fit_pose[e, :2].tolist(),
            block_theta=float(fit_pose[e, 2]),
        )

    def tail(c):
        return int(rng.integers(0, c.get("tail_max", 0) + 1))

    for e in demo_ids:
        L = int(demo_lens[e])
        for _ in range(src["exact"]["reps"]):
            add("exact", e, dict(), L, init=init_of(e))
        for sigma in src["gauss"]["sigmas"]:
            for _ in range(src["gauss"]["reps"]):
                t = tail(src["gauss"])
                add("gauss", e, dict(sigma=float(sigma), tail=t), L + t, init=init_of(e))
        for _ in range(src["offset"]["reps"]):
            t = tail(src["offset"])
            add("offset", e, dict(tail=t), L + t, init=init_of(e))
        for _ in range(src["randseg"]["reps"]):
            t = tail(src["randseg"])
            add("randseg", e, dict(tail=t), L + t, init=init_of(e))
    sc = src["scripted"]
    lo, hi = sc["seed_range"]
    seeds = rng.choice(np.arange(lo, hi + 1), size=sc["n_episodes"], replace=False)
    for s in seeds:
        add("scripted", -1, dict(), int(rng.integers(sc["length"][0], sc["length"][1] + 1)), reset_seed=int(s))
    return specs


def _open_loop_actions(spec, base, cfg, rng):
    src = cfg["sources"]
    a = np.array(base, dtype=np.float64)
    L = len(a)
    p = spec["params"]
    s = spec["source"]
    if s == "gauss":
        a = a + rng.normal(0.0, p["sigma"], size=a.shape)
    elif s == "offset":
        c = src["offset"]
        n_w = max(1, int(round(L * c["windows_per_100_steps"] / 100)))
        for _ in range(n_w):
            w = int(rng.integers(c["window_len"][0], c["window_len"][1] + 1))
            t0 = int(rng.integers(0, max(1, L - w)))
            mag = rng.uniform(0, c["offset_max"])
            ang = rng.uniform(-np.pi, np.pi)
            a[t0 : t0 + w] += mag * np.array([np.cos(ang), np.sin(ang)])
    elif s == "randseg":
        c = src["randseg"]
        m = c["point_margin"]
        for _ in range(int(rng.integers(c["n_segments"][0], c["n_segments"][1] + 1))):
            w = int(rng.integers(c["seg_len"][0], c["seg_len"][1] + 1))
            t0 = int(rng.integers(0, max(1, L - w)))
            w = min(w, L - t0)
            if rng.random() < c["p_point"]:
                a[t0 : t0 + w] = rng.uniform(m, 512 - m, size=2)
            else:
                steps = rng.normal(0, c["walk_std"], size=(w, 2))
                a[t0 : t0 + w] = np.clip(a[t0] + np.cumsum(steps, 0), 0, 512)
    t = p.get("tail", 0)
    if t:
        steps = rng.normal(0, cfg["tail"]["walk_std"], size=(t, 2))
        start = a[-1] if L else np.array([256.0, 256.0])
        a = np.concatenate([a, np.clip(start + np.cumsum(steps, 0), 0, 512)])
    return np.clip(a[: spec["length"]], cfg["action_low"], cfg["action_high"])


class ScriptedPusher:
    """Move behind the block (w.r.t. the direction to the goal), then push toward the goal with noise."""

    def __init__(self, c: dict, rng: np.random.Generator):
        self.c, self.rng = c, rng
        self.goal_cog = cog_from_origin(GOAL[:2], GOAL[2])
        self.timer = 0
        self.phase = "approach"

    def _replan(self, cog):
        d = self.goal_cog - cog
        n = np.linalg.norm(d)
        if n < 10:
            ang = self.rng.uniform(-np.pi, np.pi)
            d, n = np.array([np.cos(ang), np.sin(ang)]), 1.0
        self.u = d / n
        self.perp = np.array([-self.u[1], self.u[0]])
        self.lat = self.rng.uniform(-self.c["lateral_max"], self.c["lateral_max"])
        self.behind = cog - self.u * self.c["behind_dist"] + self.perp * self.lat
        self.timer = int(self.rng.integers(self.c["replan_every"][0], self.c["replan_every"][1] + 1))
        self.phase = "approach"

    def act(self, agent_xy, block_xy, block_theta):
        cog = cog_from_origin(block_xy, block_theta)
        if self.timer <= 0:
            self._replan(cog)
        self.timer -= 1
        if self.phase == "approach" and np.linalg.norm(agent_xy - self.behind) < 20:
            self.phase = "push"
        tgt = self.behind if self.phase == "approach" else agent_xy + self.u * self.c["push_step"]
        tgt = tgt + self.rng.normal(0, self.c["noise_sigma"], size=2)
        if self.rng.random() < self.c["p_random_step"]:
            tgt = self.rng.uniform(0, 512, size=2)
        return np.clip(tgt, 0, 512)


_W: dict = {}


def _worker_init(cfg, demo_actions):
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from pwg.data.env_utils import make_env

    _W["cfg"] = cfg
    _W["demo_actions"] = demo_actions
    _W["env"] = make_env("state")


def run_episode(spec, cfg=None, demo_actions=None, env=None) -> dict:
    from pwg.data.env_utils import get_state, set_state

    cfg = cfg or _W["cfg"]
    demo_actions = demo_actions if demo_actions is not None else _W["demo_actions"]
    env = env or _W["env"]
    u = env.unwrapped
    rng = _rng(cfg["master_seed"], 2, spec["idx"])
    if spec["source"] == "scripted":
        env.reset(seed=spec["reset_seed"])
        actions = None
        pusher = ScriptedPusher(cfg["sources"]["scripted"], rng)
    else:
        set_state(env, spec["init"])
        actions = _open_loop_actions(spec, demo_actions[spec["demo_id"]], cfg, rng)
    T = spec["length"] if actions is None else len(actions)
    frames = np.empty((T + 1, *FRAME_SHAPE), np.uint8)
    agent = np.empty((T + 1, 2), np.float32)
    block = np.empty((T + 1, 3), np.float32)
    cov = np.empty(T + 1, np.float32)
    act = np.empty((T, 2), np.float32)
    for t in range(T + 1):
        st = get_state(env)
        frames[t] = u._render()
        agent[t], block[t, :2], block[t, 2], cov[t] = st["agent_xy"], st["block_xy"], st["block_theta"], st["coverage"]
        if t == T:
            break
        a = pusher.act(st["agent_xy"], st["block_xy"], st["block_theta"]) if actions is None else actions[t]
        a = np.asarray(a, dtype=np.float32)
        act[t] = a
        u.step(a)
    return dict(idx=spec["idx"], frames=frames, agent=agent, block=block, coverage=cov, action=act)


def _run_wrapped(spec):
    return run_episode(spec)


def generate(
    cfg: dict, specs: list[dict], demo_actions: list, out_dir: Path, workers: int, chunksize: int = 2, log=print
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths = np.array([s["length"] for s in specs], dtype=np.int64)
    obs_from = np.concatenate([[0], np.cumsum(lengths + 1)[:-1]]).astype(np.int64)
    n_rows = int((lengths + 1).sum())
    frames = np.memmap(out_dir / "frames.u8", dtype=np.uint8, mode="w+", shape=(n_rows, *FRAME_SHAPE))
    agent = np.zeros((n_rows, 2), np.float32)
    block = np.zeros((n_rows, 3), np.float32)
    cov = np.zeros(n_rows, np.float32)
    action = np.full((n_rows, 2), np.nan, np.float32)
    t0 = time.time()
    done_rows = 0
    t_first = None

    def consume(it):
        nonlocal done_rows, t_first
        for k, r in enumerate(it):
            if t_first is None:
                t_first = time.time() - t0
            i = r["idx"]
            s, T = obs_from[i], lengths[i]
            frames[s : s + T + 1] = r["frames"]
            agent[s : s + T + 1], block[s : s + T + 1], cov[s : s + T + 1] = r["agent"], r["block"], r["coverage"]
            action[s : s + T] = r["action"]
            done_rows += T + 1
            if log and (k + 1) % max(1, len(specs) // 20) == 0:
                el = time.time() - t0
                log(f"  {k + 1}/{len(specs)} episodes, {done_rows} frames, {el:.0f}s, {done_rows / el:.0f} frames/s")

    if workers <= 1:
        from pwg.data.env_utils import make_env

        env = make_env("state")
        try:
            consume(run_episode(s, cfg, demo_actions, env) for s in specs)
        finally:
            env.close()
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init, initargs=(cfg, demo_actions)) as pool:
            consume(pool.imap(_run_wrapped, specs, chunksize=chunksize))
    wall = time.time() - t0
    frames.flush()
    del frames
    (out_dir / "frames.json").write_text(
        json.dumps(dict(shape=[n_rows, *FRAME_SHAPE], dtype="uint8", order="C", file="frames.u8"))
    )
    src_code = np.array([SOURCES.index(s["source"]) for s in specs], np.int8)
    np.savez(out_dir / "steps.npz", agent_pos=agent, block_pose=block, coverage=cov, action=action)
    np.savez(
        out_dir / "episodes.npz",
        obs_from=obs_from,
        length=lengths,
        source=src_code,
        source_names=np.array(SOURCES),
        demo_id=np.array([s["demo_id"] for s in specs], np.int64),
        reset_seed=np.array([s["reset_seed"] for s in specs], np.int64),
        sigma=np.array([s["params"].get("sigma", 0.0) for s in specs], np.float32),
        tail=np.array([s["params"].get("tail", 0) for s in specs], np.int64),
        params_json=np.array([json.dumps(s["params"]) for s in specs]),
    )
    seeds = np.array(sorted({s["reset_seed"] for s in specs if s["reset_seed"] >= 0}), np.int64)
    np.save(out_dir / "seeds.npy", seeds)
    steady = (n_rows - (lengths[0] + 1)) / max(wall - t_first, 1e-9)
    return dict(
        wall_s=wall,
        startup_s=t_first,
        steady_frames_per_s=steady,
        n_rows=n_rows,
        n_transitions=int(lengths.sum()),
        n_episodes=len(specs),
        frames_per_s=n_rows / wall,
    )
