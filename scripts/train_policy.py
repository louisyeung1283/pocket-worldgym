"""Train a LeRobot PushT policy (diffusion or VQ-BeT) on the TRAIN demo split only."""

from __future__ import annotations

import argparse
import json
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_cfg(path) -> dict:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    C = yaml.safe_load(p.read_text())
    C.setdefault("name", p.stem)
    return C


def split_episodes(C: dict) -> list[int]:
    d = C["data"]
    sp = json.loads((ROOT / d.get("split_file", "data/pusht_pert_v1/splits.json")).read_text())
    return sorted(int(e) for e in sp["demo_ids"][d.get("split", "train")])


def make_policy_cfg(C: dict, device: str):
    import lerobot.policies  # noqa: F401  (registers policy config classes)
    from lerobot.configs.policies import PreTrainedConfig

    P = C["policy"]
    pcfg = PreTrainedConfig.from_pretrained(P["base"])
    for k, v in (P.get("overrides") or {}).items():
        if not hasattr(pcfg, k):
            raise KeyError(f"{type(pcfg).__name__} has no field {k!r}")
        setattr(pcfg, k, tuple(v) if isinstance(v, list) else v)
    pcfg.pretrained_path = None
    pcfg.device = device
    return pcfg


def train_stats(ds, pcfg, use_imagenet_stats: bool = True) -> dict:
    from lerobot.utils.constants import IMAGENET_STATS

    stats = {}
    for key in ("observation.state", "action"):
        x = np.stack(ds.hf_dataset.with_format("numpy")[key]).astype(np.float64)
        stats[key] = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)])}
    for key in ds.meta.camera_keys:
        if pcfg.normalization_mapping.get("VISUAL") is not None and str(pcfg.normalization_mapping["VISUAL"]).endswith(
            "IDENTITY"
        ):
            continue
        if not use_imagenet_stats:
            raise NotImplementedError("only ImageNet image stats are supported (as in the published PushT runs)")
        stats[key] = {k: np.asarray(v, dtype=np.float32) for k, v in IMAGENET_STATS.items()}
    return stats


def attach_frame_cache(ds) -> np.ndarray:
    from pwg.data.demos import decode_video

    reader = ds._ensure_reader()
    meta = reader._meta
    caches = {}
    for key in meta.video_keys:
        paths = {str(meta.get_video_file_path(int(e), key)) for e in (ds.episodes or range(meta.total_episodes))}
        assert len(paths) == 1, f"frame cache expects one video file per key, got {paths}"
        caches[key] = decode_video(meta.root / paths.pop())
    fps = meta.fps

    def query_videos(query_timestamps, ep_idx):
        ep = meta.episodes[ep_idx]
        out = {}
        for key, ts in query_timestamps.items():
            g = np.rint((np.asarray(ts, dtype=np.float64) + ep[f"videos/{key}/from_timestamp"]) * fps).astype(np.int64)
            out[key] = torch.from_numpy(caches[key][g]).permute(0, 3, 1, 2).squeeze(0)
        return out

    reader._query_videos = query_videos
    return caches


def build_dataset(C: dict, pcfg, frame_cache: bool = True):
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo = C["data"].get("repo_id", "lerobot/pusht")
    meta = LeRobotDatasetMetadata(repo)
    eps = split_episodes(C)
    ds = LeRobotDataset(
        repo,
        episodes=eps,
        delta_timestamps=resolve_delta_timestamps(pcfg, meta),
        return_uint8=True,
        video_backend="pyav",
    )
    if frame_cache:
        attach_frame_cache(ds)
    return ds


def build(C: dict, device: str, frame_cache: bool = True):
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class

    pcfg = make_policy_cfg(C, device)
    ds = build_dataset(C, pcfg, frame_cache)
    stats = train_stats(ds, pcfg, C["data"].get("use_imagenet_stats", True))
    policy = get_policy_class(pcfg.type)(pcfg).to(device)
    pre, post = make_pre_post_processors(pcfg, dataset_stats=stats)
    sampler = EpisodeAwareSampler(
        ds.meta.episodes["dataset_from_index"],
        ds.meta.episodes["dataset_to_index"],
        episode_indices_to_use=ds.episodes,
        drop_n_first_frames=getattr(pcfg, "drop_n_first_frames", 0),
        drop_n_last_frames=getattr(pcfg, "drop_n_last_frames", 0),
        shuffle=True,
        seed=int(C["train"]["seed"]),
        absolute_to_relative_idx=ds.absolute_to_relative_idx,
    )
    return pcfg, ds, stats, policy, pre, post, sampler


def preprocess(batch, ds, pre):
    from lerobot.scripts.lerobot_train import _preprocess_dataset_batch

    return _preprocess_dataset_batch(batch, ds.meta.camera_keys, {}, pre)


def flop_split(counts: dict) -> dict:
    tot = counts.get("Global", {})
    conv = sum(int(v) for k, v in tot.items() if "conv" in str(k))
    return {"conv": conv, "matmul_other": sum(int(v) for v in tot.values()) - conv}


def export(policy, pre, post, out_dir: Path):
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(tmp)
    pre.save_pretrained(tmp)
    post.save_pretrained(tmp)
    if out_dir.exists():
        import shutil

        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def vqvae_steps(policy):
    return getattr(getattr(getattr(policy, "vqbet", None), "action_head", None), "vqvae_model", None)


def rng_state(dev):
    return {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if dev == "cuda" else None,
    }


def set_rng_state(s, dev):
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"].cpu())
    if dev == "cuda" and s.get("cuda") is not None:
        torch.cuda.set_rng_state(s["cuda"].cpu())


def save_resume(path: Path, step, policy, opt, sched, dev):
    vq = vqvae_steps(policy)
    sd = {
        "step": step,
        "model": policy.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "rng": rng_state(dev),
        "vqvae_optimized_steps": vq.optimized_steps if vq is not None else None,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(sd, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many total steps (smoke)")
    ap.add_argument("--bench", type=int, default=0, help="time N steps after 1 warm-up, count FLOPs, exit")
    ap.add_argument("--out-root", default=str(ROOT / "checkpoints" / "policies"))
    args = ap.parse_args()

    C = load_cfg(args.config)
    T = C["train"]
    name, dev = C["name"], args.device
    total = int(T["steps"])
    stop_at = min(total, args.max_steps) if args.max_steps else total
    out = Path(args.out_root) / name

    from lerobot.utils.random_utils import set_seed

    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if T.get("vram_cap_gb"):
            total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            torch.cuda.set_per_process_memory_fraction(min(1.0, float(T["vram_cap_gb"]) / total_gb))
    set_seed(int(T["seed"]))

    t0 = time.time()
    pcfg, ds, stats, policy, pre, post, sampler = build(C, dev, frame_cache=T.get("frame_cache", True))
    n_params = sum(p.numel() for p in policy.parameters())
    print(
        f"[train] {name}: {pcfg.type} {n_params / 1e6:.1f}M params, {ds.num_episodes} train episodes, "
        f"{len(sampler)} samples, build {time.time() - t0:.1f}s",
        flush=True,
    )

    opt_cfg = pcfg.get_optimizer_preset()
    opt = opt_cfg.build(policy.get_optim_params())
    sched = pcfg.get_scheduler_preset().build(opt, total)
    grad_clip = float(T.get("grad_clip", getattr(opt_cfg, "grad_clip_norm", 10.0)))
    B = int(T["batch"])
    amp = bool(T.get("amp_bf16", False)) and dev == "cuda"

    from lerobot.datasets.sampler import compute_sampler_state

    step = 0
    ck = out / "resume.pt"
    if ck.exists() and not args.bench:
        sd = torch.load(ck, map_location=dev, weights_only=False)
        policy.load_state_dict(sd["model"])
        opt.load_state_dict(sd["opt"])
        sched.load_state_dict(sd["sched"])
        set_rng_state(sd["rng"], dev)
        step = int(sd["step"])
        vq = vqvae_steps(policy)
        if vq is not None and sd.get("vqvae_optimized_steps") is not None:
            vq.optimized_steps = sd["vqvae_optimized_steps"]
        print(f"[train] resumed from step {step}", flush=True)
    sampler.load_state_dict(compute_sampler_state(step, len(sampler), B, 1))

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=B,
        sampler=sampler,
        num_workers=0,
        drop_last=False,
        pin_memory=(dev == "cuda"),
        generator=torch.Generator().manual_seed(int(T["seed"])),
    )
    q: queue.Queue = queue.Queue(maxsize=int(T.get("prefetch", 4)))
    stop = threading.Event()

    def producer():
        while not stop.is_set():
            for b in loader:
                while not stop.is_set():
                    try:
                        q.put(b, timeout=1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    return

    threading.Thread(target=producer, daemon=True).start()

    def train_step(batch):
        policy.train()
        batch = preprocess(batch, ds, pre)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            loss, logs = policy(batch)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if hasattr(policy, "update"):
            policy.update()
        return loss, gn, logs

    if args.bench:
        from torch.utils.flop_counter import FlopCounterMode

        n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)

        def phase(label):
            train_step(q.get())
            fc = FlopCounterMode(display=False)
            with fc:
                train_step(q.get())
            times = []
            for _ in range(args.bench):
                b = q.get()
                ts = time.perf_counter()
                train_step(b)
                times.append(time.perf_counter() - ts)
            fl = flop_split(fc.get_flop_counts())
            adam_s = 28 * sum(p.numel() for p in policy.parameters() if p.requires_grad) / 117e9
            est = {
                f"eff{int(e * 100)}": fl["conv"] / (6.6e12 * e) + fl["matmul_other"] / (12.9e12 * e) + adam_s
                for e in (0.3, 0.5)
            }
            return {
                "phase": label,
                "s_per_step": times,
                "s_per_step_median": float(np.median(times)),
                "flops_per_step": fl,
                "adam_s_per_step_at_117GBps": adam_s,
                "gpu_s_per_step_est": est,
                "gpu_h_per_10k_est": {k: v * 1e4 / 3600 for k, v in est.items()},
            }

        phases = [phase("main")]
        if pcfg.type == "vqbet":
            vq = vqvae_steps(policy)
            phases[0]["phase"] = f"vqvae (first {pcfg.n_vqvae_training_steps} steps)"
            vq.discretized.fill_(True)
            vq.vq_layer.freeze_codebook.fill_(True)
            for p in vq.vq_layer.parameters():
                p.requires_grad = False
            phases.append(phase("gpt (after vqvae phase)"))
        res = {
            "name": name,
            "type": pcfg.type,
            "params_M": n_params / 1e6,
            "trainable_M": n_train / 1e6,
            "batch": B,
            "device": dev,
            "amp_bf16_on_gpu": bool(T.get("amp_bf16", False)),
            "threads": torch.get_num_threads(),
            "phases": phases,
        }
        it = iter(loader)
        ts = time.perf_counter()
        for _ in range(5):
            next(it)
        res["loader_s_per_batch"] = (time.perf_counter() - ts) / 5
        stop.set()
        bdir = ROOT / "results" / "policy_train"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / f"bench_{name}_{dev}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res), flush=True)
        return

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(C))
    (out / "train_episodes.json").write_text(json.dumps(ds.episodes))
    exports = sorted(int(s) for s in T.get("export_steps", [total]))
    ckpt_every = int(T.get("ckpt_every", 2000))
    log_every = int(T.get("log_every", 200))
    log_f = (out / "train_log.jsonl").open("a")

    start = time.time()
    t_last = start
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    loss = gn = None
    try:
        while step < stop_at:
            loss, gn, logs = train_step(q.get())
            step += 1
            if step % log_every == 0 or step == stop_at:
                now = time.time()
                rec = {
                    "step": step,
                    "loss": loss.item(),
                    "grad_norm": gn.item(),
                    "lr": sched.get_last_lr()[0],
                    "s_per_step": (now - t_last) / (log_every if step % log_every == 0 else max(1, step % log_every)),
                    "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3 if dev == "cuda" else 0.0,
                    **{
                        k: float(v)
                        for k, v in (logs or {}).items()
                        if np.isscalar(v) or (torch.is_tensor(v) and v.numel() == 1)
                    },
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                t_last = now
            if step in exports:
                export(policy, pre, post, out / f"step_{step:07d}")
                print(f"[train] exported step {step}", flush=True)
            if step % ckpt_every == 0 or step == stop_at:
                save_resume(ck, step, policy, opt, sched, dev)
    finally:
        stop.set()
        log_f.close()
    end = time.time()
    peak = torch.cuda.max_memory_allocated() / 1024**3 if dev == "cuda" else 0.0
    summary = {
        "name": name,
        "type": pcfg.type,
        "params_M": n_params / 1e6,
        "steps": step,
        "batch": B,
        "wall_h": (end - start) / 3600,
        "peak_vram_gb": peak,
        "device": dev,
        "train_episodes": len(ds.episodes),
        "exports": [s for s in exports if s <= step],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
