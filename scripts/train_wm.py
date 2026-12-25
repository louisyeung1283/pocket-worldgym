"""Train the action-conditioned flow-matching world model."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pwg.wm.model import FlowWorldModel, WMConfig, count_params, flow_matching_loss, sample_next  # noqa: E402
from pwg.wm.sampler import make_sampler, rollout_open_loop  # noqa: E402


def to_model_inputs(b: dict, dev, ctx_noise_max: float = 0.0, gen: torch.Generator | None = None):
    obs = torch.from_numpy(b["obs"]).to(dev, non_blocking=True)
    B, n, H, W, C = obs.shape
    obs = obs.permute(0, 1, 4, 2, 3).reshape(B, n * C, H, W).float().div_(127.5).sub_(1)
    nxt = torch.from_numpy(b["next"]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
    act = torch.from_numpy(b["act"]).to(dev, non_blocking=True).float()
    st = torch.from_numpy(b["next_state"]).to(dev, non_blocking=True).float()
    if ctx_noise_max > 0:
        sig = torch.rand(B, 1, 1, 1, device=dev) * ctx_noise_max
        obs = obs + sig * torch.randn_like(obs)
    obs = obs.contiguous(memory_format=torch.channels_last)
    nxt = nxt.contiguous(memory_format=torch.channels_last)
    return obs, act, nxt, st


def rollout_batch(model, b, dev, R, K, ctx_noise_max, rng):
    obs, act, _, _ = to_model_inputs({k: b[k] for k in ("obs", "act", "next", "next_state")}, dev, ctx_noise_max)
    r = int(rng.integers(1, R + 1))
    fut = torch.from_numpy(b["fut_act"]).to(dev).float()
    n = act.shape[1]
    win = obs.contiguous()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
        for j in range(r - 1):
            x, _ = sample_next(model, win, act, steps=K)
            win = torch.cat([win[:, 3:], x.float().clamp(-1, 1)], 1)
            act = torch.cat([act, fut[:, j : j + 1]], 1)[:, -n:]
    tgt = torch.from_numpy(b["targets"][:, r - 1]).to(dev).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
    st = torch.from_numpy(b["target_states"][:, r - 1]).to(dev).float()
    return (
        win.contiguous(memory_format=torch.channels_last),
        act,
        tgt.contiguous(memory_format=torch.channels_last),
        st,
        r,
    )


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm.detach(), 1 - decay)


def save_ckpt(path: Path, step, model, ema, opt, sched, cfg, rng_state, dev="cuda"):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "cfg": cfg,
            "rng": rng_state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if dev == "cuda" else None,
        },
        tmp,
    )
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="override total steps (e.g. smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop after this much wall time")
    args = ap.parse_args()
    C = yaml.safe_load(Path(args.config).read_text())
    name = C["name"]
    out = ROOT / "checkpoints" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(exist_ok=True)
    total = args.max_steps or C["train"]["steps"]
    dev = args.device

    torch.manual_seed(C["seed"])
    np_rng = np.random.default_rng(C["seed"])
    nc = C["model"]["num_steps_conditioning"]
    sampler = make_sampler(
        C["data"]["root"],
        C["data"].get("split", "train"),
        nc,
        only_episode=C["data"].get("only_episode"),
        weights=C["data"].get("weights"),
    )
    val_sampler = None
    if C["data"].get("val_split"):
        val_sampler = make_sampler(C["data"]["root"], C["data"]["val_split"], nc, weights=C["data"].get("weights"))

    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    mcfg = WMConfig(**C["model"])
    model = FlowWorldModel(mcfg).to(dev).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    T = C["train"]
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=T["lr"],
        weight_decay=T.get("weight_decay", 0.0),
        betas=(0.9, 0.99),
        fused=(dev == "cuda"),
    )
    warm = max(int(T.get("warmup", 1000)), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / total))) * 0.9 + 0.1)
    )
    step = 0
    ck = out / "last.pt"
    if T.get("init_from") and not ck.exists():
        sd = torch.load(ROOT / T["init_from"], map_location=dev, weights_only=True)
        model.load_state_dict(sd["ema"])
        ema.load_state_dict(sd["ema"])
        print(f"initialised from {T['init_from']} (ema weights)")
    ro_rng = np.random.default_rng(C["seed"] + 1)
    if ck.exists():
        sd = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(sd["model"])
        ema.load_state_dict(sd["ema"])
        opt.load_state_dict(sd["opt"])
        sched.load_state_dict(sd["sched"])
        step = sd["step"]
        rng_saved = sd.get("rng")
        if isinstance(rng_saved, dict) and "ro" in rng_saved:
            np_rng.bit_generator.state = rng_saved["np"]
            ro_rng.bit_generator.state = rng_saved["ro"]
        elif rng_saved is not None:
            np_rng.bit_generator.state = rng_saved
        if sd.get("torch_rng") is not None:
            torch.set_rng_state(sd["torch_rng"].cpu())
        if dev == "cuda" and sd.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(sd["cuda_rng"].cpu())
        print(f"resumed from step {step}")
    n_params = count_params(model)
    print(f"{name}: {n_params / 1e6:.2f}M params, {len(sampler)} train windows, total steps {total}", flush=True)
    (out / "config.yaml").write_text(yaml.safe_dump(C))

    B = T["batch"]
    import queue
    import threading

    q: queue.Queue = queue.Queue(maxsize=6)
    stop = threading.Event()

    RO = T.get("rollout")
    B_ro = int(round(B * RO["frac"])) if RO else 0
    prod_seed = int(np_rng.integers(1 << 62)) if step == 0 else [int(C["seed"]), int(step)]

    def producer():
        r = np.random.default_rng(prod_seed)
        while not stop.is_set():
            item = (sampler.sample(B - B_ro, r), sampler.sample_seq(B_ro, r, RO["R"]) if B_ro else None)
            while not stop.is_set():
                try:
                    q.put(item, timeout=1.0)
                    break
                except queue.Full:
                    pass

    threading.Thread(target=producer, daemon=True).start()
    log_f = (out / "train_log.jsonl").open("a")
    t_start = time.time()
    t_last = time.time()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def _rng_bundle():
        return {"np": np_rng.bit_generator.state, "ro": ro_rng.bit_generator.state}

    try:
        while step < total:
            if args.max_minutes and (time.time() - t_start) > args.max_minutes * 60:
                save_ckpt(ck, step, model, ema, opt, sched, C, _rng_bundle(), dev)
                break
            b, bro = q.get()
            obs, act, nxt, st = to_model_inputs(b, dev, T.get("ctx_noise_max", 0.0))
            with torch.autocast("cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                loss, logs = flow_matching_loss(
                    model,
                    obs,
                    act,
                    nxt,
                    st,
                    logit_normal=T.get("logit_normal", True),
                    state_weight=T.get("state_weight", 0.1),
                )
            if bro is not None:
                ro, ra, rn, rs, r = rollout_batch(
                    model, bro, dev, RO["R"], RO.get("K", 2), T.get("ctx_noise_max", 0.0), ro_rng
                )
                with torch.autocast("cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    l2, lg2 = flow_matching_loss(
                        model,
                        ro,
                        ra,
                        rn,
                        rs,
                        logit_normal=T.get("logit_normal", True),
                        state_weight=T.get("state_weight", 0.1),
                    )
                f = B_ro / B
                loss = (1 - f) * loss + f * l2
                logs["loss_ro"] = lg2["loss_img"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), T.get("grad_clip", 1.0))
            opt.step()
            sched.step()
            step += 1
            ema_update(ema, model, T.get("ema_decay", 0.999) if step > warm else 0.0)
            if step % T.get("log_every", 500) == 0:
                now = time.time()
                rec = {
                    "step": step,
                    "loss": loss.item(),
                    **{k: v.item() for k, v in logs.items()},
                    "grad_norm": gn.item(),
                    "lr": sched.get_last_lr()[0],
                    "steps_per_s": T.get("log_every", 500) / (now - t_last),
                    "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3 if dev == "cuda" else 0,
                }
                if val_sampler is not None:
                    with (
                        torch.random.fork_rng(devices=[torch.cuda.current_device()] if dev == "cuda" else []),
                        torch.no_grad(),
                        torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")),
                    ):
                        vb = val_sampler.sample(B, np.random.default_rng(0))
                        vo, va, vn, vs = to_model_inputs(vb, dev)
                        torch.manual_seed(0)
                        vl, vlogs = flow_matching_loss(
                            ema,
                            vo,
                            va,
                            vn,
                            vs,
                            logit_normal=T.get("logit_normal", True),
                            state_weight=T.get("state_weight", 0.1),
                        )
                    rec["val_loss_img"] = vlogs["loss_img"].item()
                    rec["val_loss_state"] = vlogs.get("loss_state", torch.tensor(0.0)).item()
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                t_last = now
            if step % T.get("ckpt_every", 5000) == 0 or step == total:
                save_ckpt(ck, step, model, ema, opt, sched, C, _rng_bundle(), dev)
                if step % T.get("keep_every", 25000) == 0 or step == total:
                    torch.save({"step": step, "ema": ema.state_dict(), "cfg": C}, out / f"ema_{step:07d}.pt")
            if step % T.get("preview_every", 10000) == 0 or step == total:
                ps = val_sampler or sampler
                try:
                    rollout_open_loop(
                        ema,
                        ps,
                        out / "previews" / f"step_{step:07d}.gif",
                        dev=dev,
                        steps=C.get("preview", {}).get("horizon", 50),
                        euler_steps=C.get("preview", {}).get("euler_steps", 2),
                    )
                except Exception as e:
                    print(f"preview failed: {e!r}", flush=True)
    finally:
        stop.set()
        log_f.close()
    end = time.time()
    peak = torch.cuda.max_memory_allocated() / 1024**3 if dev == "cuda" else 0.0
    summary = {"name": name, "params": n_params, "steps": step, "wall_h": (end - t_start) / 3600, "peak_vram_gb": peak}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
