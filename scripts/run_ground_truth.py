"""Ground-truth rollouts for a policy set: N eval seeds x H steps of real gym-pusht coverage per policy."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def load_set(path) -> list[str]:
    d = yaml.safe_load((ROOT / path if not Path(path).is_absolute() else Path(path)).read_text())
    return list(d["policies"])


def wilson(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="yaml with `policies: [configs/policies/<p>.yaml, ...]`")
    ap.add_argument("--seeds-config", default="configs/eval_seeds.yaml")
    ap.add_argument("--n-episodes", type=int, default=None, help="first N eval seeds (default: all)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--vec", default="auto", choices=["auto", "async", "sync"])
    ap.add_argument("--only", nargs="*", default=None, help="subset of policy names")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ground_truth"))
    args = ap.parse_args()

    from pwg.eval.rollouts import make_vec_env, run_batch
    from pwg.policies import PolicyConfig, episode_noise_seed

    seeds_all = [int(s) for s in yaml.safe_load((ROOT / args.seeds_config).read_text())["eval_seeds"]]
    seeds = seeds_all[: args.n_episodes] if args.n_episodes else seeds_all
    n, H = len(seeds), args.max_steps
    B = min(args.batch, n)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfgs = []
    for p in load_set(args.set):
        c = PolicyConfig.from_yaml(p)
        c.noise_seed = args.noise_seed
        if args.only is None or c.name in args.only:
            cfgs.append((p, c))
    todo = [(p, c) for p, c in cfgs if not (out_dir / f"{c.name}.npz").exists()]
    for p, c in cfgs:
        if (p, c) not in todo:
            print(f"[gt] {c.name}: done, skipping", flush=True)
    if not todo:
        return

    import torch

    from pwg.policies import load_policy

    env, vec_mode = make_vec_env(B, H, args.vec)
    noise_seeds = np.asarray([episode_noise_seed(args.noise_seed, s) for s in seeds], dtype=np.uint64)
    try:
        for pth, cfg in todo:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            pol = load_policy(cfg, device=args.device)
            print(f"[gt] {cfg.name}: {pol.describe()} | N={n} H={H} B={B} vec={vec_mode}", flush=True)
            part = out_dir / f"{cfg.name}.partial.npz"
            cov = np.zeros((n, H), np.float32)
            succ = np.zeros(n, bool)
            dstep = np.zeros(n, np.int32)
            done_n = 0
            if part.exists():
                with np.load(part) as z:
                    if list(z["seeds"]) == seeds and z["coverage"].shape[1] == H:
                        done_n = int(z["done_n"])
                        cov[:done_n], succ[:done_n], dstep[:done_n] = (
                            z["coverage"][:done_n],
                            z["success"][:done_n],
                            z["done_step"][:done_n],
                        )
                        print(f"[gt] {cfg.name}: resuming at episode {done_n}", flush=True)
            timers = {"policy": 0.0, "env": 0.0, "steps": 0}
            start = time.time()
            while done_n < n:
                bs = seeds[done_n : done_n + B]
                c, s, d, _ = run_batch(env, pol, bs, B, H, timers)
                cov[done_n : done_n + len(bs)], succ[done_n : done_n + len(bs)], dstep[done_n : done_n + len(bs)] = (
                    c,
                    s,
                    d,
                )
                done_n += len(bs)
                np.savez(part, coverage=cov, success=succ, done_step=dstep, seeds=np.asarray(seeds), done_n=done_n)
                print(f"[gt] {cfg.name}: {done_n}/{n}, success so far {succ[:done_n].mean():.3f}", flush=True)
            end = time.time()
            peak = torch.cuda.max_memory_allocated() / 1024**3 if args.device == "cuda" else 0.0
            max_cov = cov.max(1)
            np.savez_compressed(
                out_dir / f"{cfg.name}.npz",
                coverage=cov,
                success=succ,
                max_coverage=max_cov,
                done_step=dstep,
                seeds=np.asarray(seeds, np.int64),
                noise_seeds=noise_seeds,
            )
            k = int(succ.sum())
            res = {
                "name": cfg.name,
                "policy_config": str(pth),
                "policy": pol.describe(),
                "noise_seed": args.noise_seed,
                "n_episodes": n,
                "max_steps": H,
                "batch": B,
                "device": args.device,
                "vec_env": vec_mode,
                "success_rate": k / n,
                "n_success": k,
                "success_ci95_wilson": wilson(k, n),
                "mean_max_coverage": float(max_cov.mean()),
                "mean_final_coverage": float(cov[:, -1].mean()),
                "wall_s": end - start,
                "peak_vram_gb": peak,
                "ms_policy_per_vector_step": 1000 * timers["policy"] / max(1, timers["steps"]),
                "ms_env_per_vector_step": 1000 * timers["env"] / max(1, timers["steps"]),
            }
            (out_dir / f"{cfg.name}.json").write_text(json.dumps(res, indent=1))
            part.unlink(missing_ok=True)
            print(
                f"[gt] {cfg.name}: success {k}/{n} = {k / n:.3f}, mean max cov {max_cov.mean():.3f}, "
                f"{res['wall_s']:.0f}s, peak VRAM {peak:.2f} GB",
                flush=True,
            )
            del pol
    finally:
        env.close()


if __name__ == "__main__":
    main()
