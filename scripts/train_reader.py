"""Train the pose reader."""

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pwg.reader.data import load  # noqa: E402
from pwg.reader.model import (  # noqa: E402
    PoseReader,
    ReaderConfig,
    augment,
    count_params,
    encode_states,
    frames_to_tensor,
    pose_metrics,
    predict_states,
)


def batches(frames, targets, idx, bs, seed, n_steps, workers=3):
    qs = [queue.Queue(maxsize=4) for _ in range(workers)]

    def work(w):
        rng = np.random.default_rng([seed, w])
        for _ in range(w, n_steps, workers):
            b = np.sort(rng.choice(idx, bs, replace=False))
            qs[w].put((np.ascontiguousarray(frames[b]), targets[b]))

    for w in range(workers):
        threading.Thread(target=work, args=(w,), daemon=True).start()
    for step in range(n_steps):
        yield qs[step % workers].get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "reader_v1.yaml"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--max-train", type=int)
    ap.add_argument("--val-n", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    C = yaml.safe_load(Path(a.config).read_text())
    for k in ("steps", "batch", "max_train", "val_n", "out"):
        if getattr(a, k) is not None:
            C[k] = getattr(a, k)
    out = ROOT / C["out"]
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C["seed"])
    dev = torch.device(a.device)
    cuda = dev.type == "cuda"

    if cuda:
        torch.backends.cudnn.benchmark = True

    frames, lab = load(ROOT / C["data_dir"])
    test = lab["seed"] >= C["test_seed_min"]
    tr_idx = np.flatnonzero(~test)
    if C.get("max_train"):
        tr_idx = np.random.default_rng(C["seed"]).choice(tr_idx, min(C["max_train"], len(tr_idx)), replace=False)
    va_idx = np.sort(
        np.random.default_rng(C["seed"] + 1).choice(np.flatnonzero(test), min(C["val_n"], test.sum()), replace=False)
    )
    targets = encode_states(lab["states"])
    va_frames, va_states = np.asarray(frames[va_idx]), lab["states"][va_idx]

    cfg = ReaderConfig(**C["model"])
    model = PoseReader(cfg).to(dev)
    print(f"params {count_params(model) / 1e6:.3f}M  train {len(tr_idx)}  val {len(va_idx)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=C["lr"], weight_decay=C["weight_decay"])
    steps, warm = C["steps"], max(int(C.get("warmup", 500)), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
    )
    w = torch.tensor(C.get("loss_weights", [1, 1, 1, 1, 1, 1]), dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(C["seed"])

    hist, best, t0 = [], float("inf"), time.time()
    tl, ts = 0.0, time.time()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for step, (fb, tb) in enumerate(batches(frames, targets, tr_idx, C["batch"], C["seed"], steps), 1):
        model.train()
        x = augment(frames_to_tensor(fb, dev), C.get("aug_strength", 1.0), gen)
        y = torch.as_tensor(tb, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            pred = model(x)
        loss = (((pred.float() - y) ** 2) * w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tl += loss.item()
        if step % C["log_every"] == 0:
            print(
                f"step {step} loss {tl / C['log_every']:.3e} {(time.time() - ts) / C['log_every'] * 1000:.0f} ms/step",
                flush=True,
            )
            tl, ts = 0.0, time.time()
        if step % C["eval_every"] == 0 or step == steps:
            m = pose_metrics(predict_states(model, va_frames, dev), va_states)
            score = m["all"]["coverage_abs_mean"] + m["near_goal_cov>=0.8"].get("coverage_abs_mean", 0.0)
            rec = {
                "step": step,
                "time_s": time.time() - t0,
                **{
                    f"{s}/{k}": v
                    for s, d in m.items()
                    for k, v in d.items()
                    if k.endswith("_mean") or k.endswith("rate")
                },
            }
            hist.append(rec)
            print(
                json.dumps(
                    {
                        k: round(v, 4) if isinstance(v, float) else v
                        for k, v in rec.items()
                        if k == "step" or (k.startswith(("all/", "near_goal")) and ("mean" in k or "flip" in k))
                    }
                ),
                flush=True,
            )
            ck = {"model": model.state_dict(), "cfg": cfg.__dict__, "config": C, "step": step, "metrics": m}
            torch.save(ck, out / "last.pt")
            if score < best:
                best = score
                torch.save(ck, out / "best.pt")
    end = time.time()
    peak = torch.cuda.max_memory_allocated() / 1024**3 if cuda else 0.0
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    summary = {
        "params": count_params(model),
        "steps": steps,
        "batch": C["batch"],
        "seconds": end - t0,
        "peak_vram_gb": peak,
        "device": str(dev),
        "final": hist[-1] if hist else None,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "final"}), flush=True)


if __name__ == "__main__":
    main()
