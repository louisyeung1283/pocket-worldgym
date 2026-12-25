from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

SOURCES_V2 = ["policy_clean", "policy_gauss", "policy_randseg"]
FRAME_SHAPE = (96, 96, 3)


def build_batches(cfg: dict, exclude_seeds) -> list[list[dict]]:
    rng = np.random.default_rng([int(cfg["master_seed"]), 1])
    lo, hi = cfg["seed_range"]
    pool = np.setdiff1d(np.arange(lo, hi + 1), np.asarray(list(exclude_seeds), dtype=np.int64))
    n = cfg["n_episodes"]
    seeds = rng.choice(pool, size=n, replace=False)
    mix = cfg["mix"]
    kinds = rng.choice(len(mix), size=n, p=[m["p"] for m in mix])
    specs = []
    for i, (s, k) in enumerate(zip(seeds, kinds)):
        m = mix[k]
        p = dict(sigma=float(rng.choice(m["sigmas"])) if "sigmas" in m else 0.0)
        if m["source"] == "policy_randseg":
            segs = []
            for _ in range(int(rng.integers(m["n_segments"][0], m["n_segments"][1] + 1))):
                segs.append(
                    dict(
                        t0=int(rng.integers(m["t0"][0], m["t0"][1] + 1)),
                        len=int(rng.integers(m["seg_len"][0], m["seg_len"][1] + 1)),
                        point=bool(rng.random() < m["p_point"]),
                    )
                )
            p["segments"] = segs
        p["extra"] = int(rng.integers(cfg["extra_after_success"][0], cfg["extra_after_success"][1] + 1))
        modes = cfg["post_success"]
        p["post"] = str(rng.choice(list(modes), p=list(modes.values())))
        specs.append(dict(idx=i, source=m["source"], reset_seed=int(s), params=p))
    B = cfg["batch_size"]
    return [specs[j : j + B] for j in range(0, n, B)]


_W: dict = {}


def _worker_init(cfg):
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(int(cfg["torch_threads"]))
    from pwg.data.env_utils import make_env
    from pwg.policies.wrapper import load_policy

    _W["cfg"] = cfg
    _W["pol"] = load_policy(cfg["policy_config"], device="cpu")
    _W["envs"] = [make_env("state") for _ in range(cfg["batch_size"])]


def run_batch(batch: list[dict], cfg=None, pol=None, envs=None) -> list[dict]:
    from pwg.data.env_utils import get_state

    cfg = cfg or _W["cfg"]
    pol = pol or _W["pol"]
    envs = (envs or _W["envs"])[: len(batch)]
    T_max = cfg["max_len"]
    rngs = [np.random.default_rng([int(cfg["master_seed"]), 2, s["idx"]]) for s in batch]
    for e, s in zip(envs, batch):
        e.reset(seed=s["reset_seed"])
    pol.reset(episode_seeds=[s["reset_seed"] for s in batch])
    rec = [dict(frames=[], agent=[], block=[], cov=[], action=[]) for _ in batch]
    done = [False] * len(batch)
    hold_left = [None] * len(batch)
    success_step = [-1] * len(batch)
    last_a = [None] * len(batch)
    seg_walk: list[dict[int, np.ndarray]] = [{} for _ in batch]
    frames = [None] * len(batch)

    def observe(j):
        u = envs[j].unwrapped
        st = get_state(envs[j])
        f = u._render()
        frames[j] = f
        r = rec[j]
        r["frames"].append(f)
        r["agent"].append(st["agent_xy"])
        r["block"].append([*st["block_xy"], st["block_theta"]])
        r["cov"].append(st["coverage"])

    for j in range(len(batch)):
        observe(j)
    for t in range(T_max):
        if all(done):
            break
        obs = {"pixels": np.stack(frames), "agent_pos": np.stack([np.asarray(r["agent"][-1]) for r in rec])}
        a_pol = pol.act(obs)
        for j, s in enumerate(batch):
            if done[j]:
                continue
            p, rng = s["params"], rngs[j]
            if hold_left[j] is not None and p["post"] == "hold_action":
                a = last_a[j]
            elif hold_left[j] is not None and p["post"] == "hold_pos":
                a = np.asarray(rec[j]["agent"][-1], np.float32)
            else:
                a = a_pol[j].astype(np.float64)
                if p["sigma"] > 0:
                    a = a + rng.normal(0, p["sigma"], 2)
                for seg_i, seg in enumerate(p.get("segments", [])):
                    if seg["t0"] <= t < seg["t0"] + seg["len"]:
                        if t == seg["t0"]:
                            seg_walk[j][seg_i] = rng.uniform(20, 492, 2) if seg["point"] else a.copy()
                        elif not seg["point"]:
                            seg_walk[j][seg_i] = seg_walk[j][seg_i] + rng.normal(0, cfg["walk_std"], 2)
                        a = seg_walk[j][seg_i]
                a = np.clip(a, 0, 512).astype(np.float32)
            last_a[j] = a
            rec[j]["action"].append(a)
            envs[j].unwrapped.step(a)
            observe(j)
            cov = rec[j]["cov"][-1]
            if hold_left[j] is None and cov > 0.95:
                success_step[j] = t + 1
                hold_left[j] = p["extra"]
            elif hold_left[j] is not None:
                hold_left[j] -= 1
            if (hold_left[j] is not None and hold_left[j] <= 0) or len(rec[j]["action"]) >= T_max:
                done[j] = True
    out = []
    for j, s in enumerate(batch):
        r = rec[j]
        out.append(
            dict(
                idx=s["idx"],
                frames=np.stack(r["frames"]).astype(np.uint8),
                agent=np.asarray(r["agent"], np.float32),
                block=np.asarray(r["block"], np.float32),
                coverage=np.asarray(r["cov"], np.float32),
                action=np.asarray(r["action"], np.float32),
                success_step=success_step[j],
            )
        )
    return out


def _run_wrapped(batch):
    return run_batch(batch)


def generate_policy_data(cfg: dict, batches: list[list[dict]], out_dir: Path, workers: int, log=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [s for b in batches for s in b]
    eps = []
    agent, block, cov, action = [], [], [], []
    n_rows = 0
    t0 = time.time()
    t_first = None

    def consume(fh, it):
        nonlocal n_rows, t_first
        for k, res in enumerate(it):
            t_first = t_first or time.time() - t0
            for r in res:
                T = len(r["action"])
                fh.write(np.ascontiguousarray(r["frames"]).tobytes())
                eps.append(dict(idx=r["idx"], obs_from=n_rows, length=T, success_step=r["success_step"]))
                agent.append(r["agent"])
                block.append(r["block"])
                cov.append(r["coverage"])
                action.append(np.concatenate([r["action"], np.full((1, 2), np.nan, np.float32)]))
                n_rows += T + 1
            if log:
                el = time.time() - t0
                log(f"  batch {k + 1}/{len(batches)}: {n_rows} frames, {el:.0f}s, {n_rows / el:.0f} frames/s")

    with open(out_dir / "frames.u8", "wb") as fh:
        if workers <= 1:
            _worker_init(cfg)
            try:
                consume(fh, (run_batch(b) for b in batches))
            finally:
                for e in _W.pop("envs", []):
                    e.close()
                _W.clear()
        else:
            with mp.get_context("spawn").Pool(workers, initializer=_worker_init, initargs=(cfg,)) as pool:
                consume(fh, pool.imap(_run_wrapped, batches))
    wall = time.time() - t0
    (out_dir / "frames.json").write_text(
        json.dumps(dict(shape=[n_rows, *FRAME_SHAPE], dtype="uint8", order="C", file="frames.u8"))
    )
    np.savez(
        out_dir / "steps.npz",
        agent_pos=np.concatenate(agent),
        block_pose=np.concatenate(block),
        coverage=np.concatenate(cov),
        action=np.concatenate(action),
    )
    assert [e["idx"] for e in eps] == [s["idx"] for s in specs]
    np.savez(
        out_dir / "episodes.npz",
        obs_from=np.array([e["obs_from"] for e in eps], np.int64),
        length=np.array([e["length"] for e in eps], np.int64),
        source=np.array([SOURCES_V2.index(s["source"]) for s in specs], np.int8),
        source_names=np.array(SOURCES_V2),
        policy=np.array([cfg["policy_name"]] * len(specs)),
        demo_id=np.full(len(specs), -1, np.int64),
        reset_seed=np.array([s["reset_seed"] for s in specs], np.int64),
        sigma=np.array([s["params"]["sigma"] for s in specs], np.float32),
        success_step=np.array([e["success_step"] for e in eps], np.int64),
        params_json=np.array([json.dumps(s["params"]) for s in specs]),
    )
    np.save(out_dir / "seeds.npy", np.array(sorted(s["reset_seed"] for s in specs), np.int64))
    n_tr = int(sum(e["length"] for e in eps))
    return dict(
        wall_s=wall,
        startup_s=t_first,
        n_rows=n_rows,
        n_transitions=n_tr,
        n_episodes=len(specs),
        transitions_per_s=n_tr / wall,
    )
