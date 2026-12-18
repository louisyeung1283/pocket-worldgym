"""Rollout-free baselines (action MSE + cumulative deviation score, RACE-inspired) for one policy."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-config", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "baselines.yaml"))
    ap.add_argument("--episodes", type=int, default=None, help="score only the first N held-out episodes")
    ap.add_argument("--pool-episodes", type=int, default=None, help="reference pool size (default: all held-out)")
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--feature", choices=["policy", "pixels"], default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    import torch

    from pwg.eval.baselines import BaselineConfig, LeRobotSampler, compute_baselines, heldout_episodes, load_episodes
    from pwg.policies.wrapper import PolicyConfig, load_policy

    raw = yaml.safe_load(Path(args.config).read_text())
    cfg = BaselineConfig.from_dict(raw)
    for k, v in (
        ("stride", args.stride),
        ("samples_per_obs", args.samples),
        ("batch_size", args.batch_size),
        ("feature", args.feature),
    ):
        if v is not None:
            setattr(cfg, k, v)
    eps, split_src = heldout_episodes(raw)
    pool = eps[: args.pool_episodes] if args.pool_episodes else eps
    query = pool[: args.episodes] if args.episodes else pool
    pcfg = PolicyConfig.from_yaml(args.policy_config)

    torch.set_grad_enabled(False)

    t0 = time.time()
    data = load_episodes(pool, raw.get("dataset", "lerobot/pusht"))
    t_data = time.time() - t0
    wrapper = load_policy(pcfg, device=args.device)
    sampler = LeRobotSampler(wrapper)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    res = compute_baselines(data, sampler, cfg, query_eps=query)
    t_comp = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else 0.0

    s = res["summary"]
    n_full = sum(len(data[e]["action"]) - sampler.horizon + 1 for e in query)
    res.update(
        {
            "policy": wrapper.describe(),
            "config": cfg.__dict__,
            "heldout_source": split_src,
            "heldout_episodes": eps,
            "pool_episodes": pool,
            "query_episodes": query,
            "device": args.device,
            "timing": {
                "data_load_s": t_data,
                "compute_s": t_comp,
                "rows": s["n_rows"],
                "s_per_row": t_comp / max(s["n_rows"], 1),
                "peak_vram_gb": peak,
                "rows_at_stride1_for_query_eps": n_full * cfg.samples_per_obs,
            },
            "notes": (
                "diffusion_pusht was trained on all 206 lerobot/pusht demos: its held-out scores are training-set "
                "scores. lerobot/pusht has no reliable success flag; all demos are treated as successful."
            ),
        }
    )
    out = ROOT / "results" / "baselines" / f"{pcfg.name}{'_' + args.tag if args.tag else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"summary": s, "timing": res["timing"]}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
