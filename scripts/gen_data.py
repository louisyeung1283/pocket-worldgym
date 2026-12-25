"""Generate the Push-T perturbation dataset (docs/data.md)."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402


def stage_fit(cfg, out: Path, workers: int, demo_ids=None):
    from pwg.data.demos import _fit_init, fit_and_replay, load_demos

    t0 = time.time()
    D = load_demos(with_frames=True)
    t_load = time.time() - t0
    ids = list(range(D.n_episodes)) if demo_ids is None else list(demo_ids)
    jobs = []
    for e in ids:
        ep = D.episode(e)
        jobs.append(
            dict(
                e=e,
                frames=ep["frames"],
                state=ep["state"],
                action=ep["action"],
                reward=ep["reward"],
                n_theta=cfg["fit"]["n_theta"],
                refine_iters=cfg["fit"]["refine_iters"],
            )
        )
    t1 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_fit_init) as pool:
        res = sorted(pool.imap_unordered(fit_and_replay, jobs), key=lambda r: r["e"])
    t_fit = time.time() - t1
    E = D.n_episodes
    pose = np.full((E, 3), np.nan)
    state0 = D.state[D.ep_from]
    keys = [
        "mse",
        "psnr0",
        "cov_max",
        "cov_final",
        "ds_cov_max",
        "psnr_mean",
        "psnr_first10",
        "psnr_last",
        "agent_err_max",
        "early_cov_err",
        "cov_mae_30",
        "cov_mae_all",
        "cov_corr",
    ]
    st = {k: np.full(E, np.nan) for k in keys}
    resid = []
    static_psnr = []
    from pwg.data.render import PoseRenderer

    R = PoseRenderer()
    for r in res:
        e = r["e"]
        ep = D.episode(e)
        pose[e] = r["pose"]
        ds_cov = ep["reward"] * 0.95
        st["mse"][e], st["psnr0"][e] = r["mse"], r["psnr0"]
        st["cov_max"][e], st["cov_final"][e] = r["replay_cov"].max(), r["replay_cov"][-1]
        st["ds_cov_max"][e] = ds_cov.max()
        st["psnr_mean"][e] = r["replay_psnr"].mean()
        st["psnr_first10"][e] = r["replay_psnr"][:10].mean()
        st["psnr_last"][e] = r["replay_psnr"][-1]
        st["agent_err_max"][e] = r["agent_err"].max()
        st["early_cov_err"][e] = np.abs(r["replay_cov"][:10] - ds_cov[:10]).max()
        st["cov_mae_30"][e] = np.abs(r["replay_cov"][:30] - ds_cov[:30]).mean()
        st["cov_mae_all"][e] = np.abs(r["replay_cov"] - ds_cov).mean()
        if r["replay_cov"].std() > 0 and ds_cov.std() > 0:
            st["cov_corr"][e] = np.corrcoef(r["replay_cov"], ds_cov)[0, 1]
        f0 = ep["frames"][0]
        resid.append(r["fit_img"].astype(np.float64) - f0)
        empty = R.render([-300, -300], [-300, -300], 0.0)
        bg = R.render(ep["state"][0], r["pose"][:2], r["pose"][2])
        dyn = np.any(bg != empty, -1)
        dyn = cv2.dilate(dyn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        m = ~dyn
        static_psnr.append(10 * np.log10(255**2 / np.mean((bg[m].astype(float) - f0[m]) ** 2)))
    resid = np.stack(resid)
    np.savez(out / "demo_fit.npz", pose=pose, state0=state0, demo_len=D.ep_len, **st)
    np.save(out / "demo_fit_mean_residual.npy", resid.mean(0).astype(np.float32))

    def q(x):
        x = x[~np.isnan(x)]
        return {
            k: float(v)
            for k, v in zip(
                ["min", "p10", "median", "p90", "max", "mean"], [*np.percentile(x, [0, 10, 50, 90, 100]), x.mean()]
            )
        }

    succ = st["cov_max"][ids] > 0.95
    rep = dict(
        n_demos=len(ids),
        t_load_s=t_load,
        t_fit_s=t_fit,
        workers=workers,
        fit_mse=q(st["mse"][ids]),
        fit_psnr=q(st["psnr0"][ids]),
        static_region_psnr=q(np.array(static_psnr)),
        mean_residual_ours_minus_ds_rgb=resid.mean((0, 1, 2)).tolist(),
        mean_abs_residual=float(np.abs(resid).mean()),
        replay_cov_max=q(st["cov_max"][ids]),
        replay_cov_final=q(st["cov_final"][ids]),
        ds_cov_max=q(st["ds_cov_max"][ids]),
        replay_success_frac=float(succ.mean()),
        replay_cov_max_ge_0_8_frac=float((st["cov_max"][ids] >= 0.8).mean()),
        replay_psnr_mean=q(st["psnr_mean"][ids]),
        replay_psnr_first10=q(st["psnr_first10"][ids]),
        replay_psnr_last=q(st["psnr_last"][ids]),
        replay_agent_err_max=q(st["agent_err_max"][ids]),
        early_cov_err_first10=q(st["early_cov_err"][ids]),
        cov_vs_ds_mae_first30=q(st["cov_mae_30"][ids]),
        cov_vs_ds_mae_all=q(st["cov_mae_all"][ids]),
        cov_vs_ds_corr=q(st["cov_corr"][ids]),
    )
    (out / "fit_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep


def stage_gen(cfg, out: Path, workers: int, demo_ids=None, n_scripted=None, chunksize=2):
    from pwg.data.demos import load_demos
    from pwg.data.generate import build_specs, generate

    fit = np.load(out / "demo_fit.npz")
    D = load_demos(with_frames=False)
    if n_scripted is not None:
        cfg["sources"]["scripted"]["n_episodes"] = n_scripted
    specs = build_specs(cfg, D.ep_len, fit["pose"], fit["state0"], demo_ids=demo_ids)
    demo_actions = [D.episode(e)["action"] for e in range(D.n_episodes)]
    print(f"{len(specs)} episodes, {sum(s['length'] for s in specs)} transitions; workers={workers}")
    info = generate(cfg, specs, demo_actions, out, workers=workers, chunksize=chunksize)
    info["workers"] = workers
    info["disk_bytes"] = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(json.dumps(info, indent=1))
    (out / "gen_info.json").write_text(json.dumps(info, indent=1))
    return info


def stage_split(cfg, out: Path):
    from pwg.data.dataset import make_splits

    sp = make_splits(out, cfg["split"])
    (out / "splits.json").write_text(json.dumps(sp))
    print({k: len(v) for k, v in sp["episodes"].items()}, {k: len(v) for k, v in sp["demo_ids"].items()})
    return sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data_v1.yaml"))
    ap.add_argument("--stage", default="all", choices=["fit", "gen", "split", "all"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--chunksize", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--demo-ids", default=None, help="comma list (for small runs)")
    ap.add_argument("--n-scripted", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out) if args.out else ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or min(int(cfg["workers"]), os.cpu_count() or 1)
    ids = [int(x) for x in args.demo_ids.split(",")] if args.demo_ids else None
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg))
    if args.stage in ("fit", "all"):
        stage_fit(cfg, out, workers, ids)
    if args.stage in ("gen", "all"):
        stage_gen(cfg, out, workers, ids, args.n_scripted, args.chunksize)
    if args.stage in ("split", "all"):
        stage_split(cfg, out)


if __name__ == "__main__":
    main()
