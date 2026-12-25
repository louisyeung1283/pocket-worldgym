"""Open-loop and teacher-forced fidelity of the world model on held-out episodes."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pwg.eval import wm_quality as Q  # noqa: E402
from pwg.reader.model import (
    load_reader,  # noqa: E402
    predict_states,  # noqa: E402
)
from pwg.wm.sampler import WindowSampler, imagine  # noqa: E402

DATASETS = ("data/pusht_pert_v1", "data/pusht_pert_v2_policy")
HORIZONS = (1, 10, 25, 50, 100)
POSE_KEYS = ("block_px", "angle_deg", "agent_px", "cov_abs")


def rel(p):
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_absolute() and p.is_relative_to(ROOT) else str(p)


def load_episodes(root, split, n_eps, t0, rng):
    s = WindowSampler(ROOT / root, split, 4)
    bp = np.load(ROOT / root / "steps.npz")["block_pose"]
    ep = np.load(ROOT / root / "episodes.npz")
    names = [str(x) for x in ep["source_names"]]
    js = np.flatnonzero(s.length > t0)
    if n_eps and n_eps < len(js):
        js = np.sort(rng.choice(js, n_eps, replace=False))
    out = []
    for j in js:
        e = s.episode(j)
        r0, L = e["row0"], len(e["action"])
        e["states"] = Q.true_states(e["agent_pos"], bp[r0 : r0 + L + 1])
        e["source"] = names[int(ep["source"][e["episode"]])]
        e["dataset"] = Path(root).name
        out.append(e)
    return out


def padded_actions(e, t0, H):
    a = e["action"][t0 : t0 + H]
    if len(a) < H:
        a = np.concatenate([a, np.repeat(a[-1:], H - len(a), 0)])
    return a


def frame_metrics(reader, dev, pred, gt, true, valid, wm_xy=None):
    N, H = valid.shape
    m = {k: np.full((N, H), np.nan) for k in ("psnr", "ssim")}
    v = valid.ravel()
    pf, gf = pred.reshape(N * H, *pred.shape[2:])[v], gt.reshape(N * H, *gt.shape[2:])[v]
    m["psnr"].reshape(-1)[v] = Q.psnr(pf, gf)
    m["ssim"].reshape(-1)[v] = Q.ssim(pf, gf)
    st = np.zeros((N * H, 5))
    st[v] = predict_states(reader, pf, dev)
    err = Q.pose_errors(st.reshape(N, H, 5), true)
    for k in POSE_KEYS:
        m[f"reader_{k}"] = np.where(valid, err[k], np.nan)
    m["reader_maxcov_abs"] = Q.running_max_err(err["cov_pred"], err["cov_true"], valid)
    if wm_xy is not None:
        m["wm_agent_px"] = np.where(valid, np.linalg.norm(wm_xy - true[..., :2], axis=-1), np.nan)
    return m


def run_open_loop(model, reader, dev, eps, t0, H, K, seed, batch):
    chunks, gif = [], []
    for i in range(0, len(eps), batch):
        es = eps[i : i + batch]
        ctx = np.stack([e["frames"][t0 - 3 : t0 + 1] for e in es])
        ctx_a = np.stack([e["action"][t0 - 3 : t0] for e in es])
        fut = np.stack([padded_actions(e, t0, H) for e in es])
        g = torch.Generator(device=dev).manual_seed(seed)
        pred, xy = imagine(model, ctx, ctx_a, fut, euler_steps=K, generator=g)
        valid = np.stack([t0 + np.arange(1, H + 1) <= len(e["action"]) for e in es])
        idx = [np.minimum(t0 + np.arange(1, H + 1), len(e["action"])) for e in es]
        gt = np.stack([e["frames"][ix] for e, ix in zip(es, idx)])
        true = np.stack([e["states"][ix] for e, ix in zip(es, idx)])
        chunks.append(frame_metrics(reader, dev, pred, gt, true, valid, xy))
        gif.append((gt, pred))
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}, gif


def run_floor(reader, dev, eps, t0, H):
    out = []
    for e in eps:
        idx = np.minimum(t0 + np.arange(1, H + 1), len(e["action"]))
        valid = (t0 + np.arange(1, H + 1) <= len(e["action"]))[None]
        st = predict_states(reader, e["frames"][idx], dev)[None]
        err = Q.pose_errors(st, e["states"][idx][None])
        m = {f"floor_{k}": np.where(valid, err[k], np.nan) for k in POSE_KEYS}
        m["floor_maxcov_abs"] = Q.running_max_err(err["cov_pred"], err["cov_true"], valid)
        out.append(m)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def run_teacher_forced(model, reader, dev, eps, t0, H, K, seed, batch):
    per_ep = []
    for e in eps:
        T = min(H, len(e["action"]) - t0)
        ts = np.arange(t0, t0 + T)
        ms = []
        for i in range(0, T, batch):
            tt = ts[i : i + batch]
            ctx = np.stack([e["frames"][t - 3 : t + 1] for t in tt])
            ca = np.stack([e["action"][t - 3 : t] for t in tt])
            g = torch.Generator(device=dev).manual_seed(seed * 100003 + int(tt[0]))
            pred, xy = imagine(model, ctx, ca, e["action"][tt][:, None], euler_steps=K, generator=g)
            valid = np.ones((len(tt), 1), bool)
            ms.append(
                frame_metrics(reader, dev, pred, e["frames"][tt + 1][:, None], e["states"][tt + 1][:, None], valid, xy)
            )
        per_ep.append(
            {k: float(np.nanmean(np.concatenate([m[k] for m in ms]))) for k in ms[0] if k != "reader_maxcov_abs"}
        )
    return {k: np.array([p[k] for p in per_ep]) for k in per_ep[0]}


def groups_of(eps):
    g = {"all": np.ones(len(eps), bool)}
    for key in sorted({e["dataset"] for e in eps}):
        g[key] = np.array([e["dataset"] == key for e in eps])
    for key in sorted({f"{e['dataset']}:{e['source']}" for e in eps}):
        g[key] = np.array([f"{e['dataset']}:{e['source']}" == key for e in eps])
    return g


def summarize_ol(seed_metrics, floor, eps, hs):
    res = {}
    for gname, gm in groups_of(eps).items():
        res[gname] = {}
        for h in hs:
            d = {}
            for k in seed_metrics[0]:
                v = np.stack([s[k][:, h - 1] for s in seed_metrics])[:, gm]
                m_ep = np.nanmean(v, 0) if np.isfinite(v).any() else v[0]
                d[k] = Q.mean_sd(m_ep)
                fin = m_ep[np.isfinite(m_ep)]
                d[k]["median"] = float(np.median(fin)) if fin.size else None
                d[k]["seed_sd"] = float(np.nanmean(v.std(0))) if v.shape[0] > 1 and np.isfinite(v).any() else None
            for k in floor:
                d[k] = Q.mean_sd(floor[k][gm, h - 1])
            res[gname][h] = d
    return res


def summarize_tf(seed_metrics, eps):
    return {
        g: {k: Q.mean_sd(np.mean(np.stack([s[k] for s in seed_metrics]), 0)[gm]) for k in seed_metrics[0]}
        for g, gm in groups_of(eps).items()
    }


def write_gifs(gif_chunks, eps, path_dir, n, tag, t0):
    gt = np.concatenate([c[0] for c in gif_chunks])
    pr = np.concatenate([c[1] for c in gif_chunks])
    picked = {}
    for i, e in enumerate(eps):
        if sum(1 for j in picked if eps[j]["dataset"] == e["dataset"]) < n:
            picked[i] = e
    for i, e in picked.items():
        T = min(gt.shape[1], len(e["action"]) - t0)
        sep = np.full((T, 96, 2, 3), 255, np.uint8)
        fr = np.concatenate([gt[i, :T], sep, pr[i, :T]], 2)
        Q.save_gif(path_dir / f"{e['dataset']}_ep{e['episode']}_{e['source']}_{tag}.gif", Q.upscale(fr, 3))


def fmt(d):
    return "nan" if d["mean"] is None else f"{d['mean']:.3g}±{d['sd']:.2g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/wm_v2/ema_0100000.pt"))
    ap.add_argument("--reader", default=str(ROOT / "checkpoints/reader_v1/best.pt"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-eps", type=int, default=0, help="episodes per dataset (0 = all)")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--t0", type=int, default=3, help="index of the last real context frame (>= 3)")
    ap.add_argument("--ks", default="2")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-gifs", type=int, default=3, help="per dataset")
    ap.add_argument("--no-tf", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    assert a.t0 >= 3
    dev = Q.setup_device(a.device)
    Q.cpu_threads(a.threads or None)
    t_start = time.time()
    model, cfg = Q.load_wm(a.ckpt, dev)
    reader = load_reader(a.reader, dev)
    rng = np.random.default_rng(0)
    eps = [e for r in a.datasets.split(",") for e in load_episodes(r, a.split, a.n_eps, a.t0, rng)]
    H = a.horizon
    hs = [h for h in HORIZONS if h <= H]
    od = Q.out_dir(a.ckpt)
    tag = a.tag or f"h{H}"
    print(f"{len(eps)} episodes, H={H}, ks={a.ks}, seeds={a.seeds}, device={dev}", flush=True)
    floor = run_floor(reader, dev, eps, a.t0, H)
    out = {
        "meta": {
            "ckpt": rel(a.ckpt),
            "reader": rel(a.reader),
            "split": a.split,
            "t0": a.t0,
            "horizon": H,
            "seeds": a.seeds,
            "n_episodes": len(eps),
            "train_step": cfg.get("_step"),
            "device": str(dev),
            "episodes": [[e["dataset"], e["episode"], e["source"], len(e["action"])] for e in eps],
        },
        "results": {},
    }
    rows = []
    for K in [int(k) for k in a.ks.split(",")]:
        t1 = time.time()
        ol, tf = [], []
        for s in range(a.seeds):
            m, gif = run_open_loop(model, reader, dev, eps, a.t0, H, K, s, a.batch)
            ol.append(m)
            if s == 0 and a.n_gifs:
                write_gifs(gif, eps, od / "gifs", a.n_gifs, f"K{K}_{tag}", a.t0)
            if not a.no_tf:
                tf.append(run_teacher_forced(model, reader, dev, eps, a.t0, H, K, s, a.batch))
            for i, e in enumerate(eps):
                for h in hs:
                    rows.append(
                        {
                            "K": K,
                            "mode": "open_loop",
                            "dataset": e["dataset"],
                            "source": e["source"],
                            "episode": e["episode"],
                            "seed": s,
                            "h": h,
                            **{k: m[k][i, h - 1] for k in m},
                            **{k: floor[k][i, h - 1] for k in floor},
                        }
                    )
                if tf:
                    rows.append(
                        {
                            "K": K,
                            "mode": "teacher_forced",
                            "dataset": e["dataset"],
                            "source": e["source"],
                            "episode": e["episode"],
                            "seed": s,
                            "h": 1,
                            **{k: tf[-1][k][i] for k in tf[-1]},
                        }
                    )
        r = {"open_loop": summarize_ol(ol, floor, eps, hs), "seconds": time.time() - t1}
        if tf:
            r["teacher_forced"] = summarize_tf(tf, eps)
        out["results"][K] = r
        print(f"\nK={K} ({r['seconds']:.0f}s)")
        cols = [
            "psnr",
            "ssim",
            "reader_block_px",
            "floor_block_px",
            "reader_angle_deg",
            "floor_angle_deg",
            "reader_agent_px",
            "wm_agent_px",
            "reader_cov_abs",
            "reader_maxcov_abs",
        ]
        for g, gr in r["open_loop"].items():
            if ":" in g:
                continue
            for h in hs:
                print(
                    f"  OL {g:22s} h={h:3d} n={gr[h]['psnr']['n']:3d} " + " ".join(f"{c}={fmt(gr[h][c])}" for c in cols)
                )
            if tf:
                tg = r["teacher_forced"][g]
                print(f"  TF {g:22s}             " + " ".join(f"{c}={fmt(tg[c])}" for c in cols if c in tg))
    out["meta"]["seconds"] = time.time() - t_start
    out["meta"]["peak_vram_gb"] = Q.peak_vram_gb(dev)
    (od / f"fidelity_{tag}.json").write_text(json.dumps(out, indent=1))
    with open(od / f"fidelity_{tag}.csv", "w", newline="") as f:
        keys = sorted(
            {k for r in rows for k in r},
            key=lambda k: (k not in rows[0], list(rows[0]).index(k) if k in rows[0] else 0),
        )
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {od}  ({out['meta']['seconds']:.0f}s, peak VRAM {out['meta']['peak_vram_gb']})")


if __name__ == "__main__":
    main()
