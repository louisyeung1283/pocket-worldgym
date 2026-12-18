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
from pwg.data.env_utils import get_state, make_env, set_state  # noqa: E402
from pwg.eval import wm_quality as Q  # noqa: E402
from pwg.reader.coverage import t_world_vertices  # noqa: E402
from pwg.reader.model import (
    load_reader,  # noqa: E402
    predict_states,  # noqa: E402
)
from pwg.wm.sampler import imagine  # noqa: E402

DATASETS = ("data/pusht_pert_v1", "data/pusht_pert_v2_policy")


def rel(p):
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_absolute() and p.is_relative_to(ROOT) else str(p)


def pick_starts(root, split, n, max_dist, rng, margin=10.0):
    st = np.load(ROOT / root / "steps.npz")
    ep = np.load(ROOT / root / "episodes.npz")
    eps = json.loads((ROOT / root / "splits.json").read_text())["episodes"][split]
    rows = np.concatenate([ep["obs_from"][e] + np.arange(ep["length"][e]) for e in eps])
    epi = np.concatenate([np.full(ep["length"][e], e) for e in eps])
    d = Q.agent_block_distance(st["agent_pos"][rows], st["block_pose"][rows])
    v = t_world_vertices(st["block_pose"][rows, :2], st["block_pose"][rows, 2]).reshape(len(rows), -1, 2)
    a = st["agent_pos"][rows]
    inside = (
        (v.min((1, 2)) >= margin)
        & (v.max((1, 2)) <= 512 - margin)
        & (a.min(1) >= 15 + margin)
        & (a.max(1) <= 497 - margin)
    )
    ok = np.flatnonzero((d <= max_dist) & inside)
    pick = []
    for i in rng.permutation(ok):
        if epi[i] not in [epi[j] for j in pick]:
            pick.append(i)
        if len(pick) == n:
            break
    return [
        {
            "dataset": Path(root).name,
            "episode": int(epi[i]),
            "row": int(rows[i]),
            "agent_xy": st["agent_pos"][rows[i]].astype(np.float64),
            "block_xy": st["block_pose"][rows[i], :2].astype(np.float64),
            "block_theta": float(st["block_pose"][rows[i], 2]),
            "dist": float(d[i]),
        }
        for i in pick
    ]


def simulate(env, start, actions):
    set_state(env, start)
    u = env.unwrapped
    fr, st = [], []
    for t in range(len(actions) + 1):
        s = get_state(env)
        fr.append(u._render())
        st.append(np.r_[s["agent_xy"], s["block_xy"], s["block_theta"]])
        if t < len(actions):
            u.step(actions[t])
    return np.stack(fr), np.stack(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/wm_v2/ema_0100000.pt"))
    ap.add_argument("--reader", default=str(ROOT / "checkpoints/reader_v1/best.pt"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-starts", type=int, default=10, help="per dataset")
    ap.add_argument("--max-dist", type=float, default=30.0, help="agent-to-block outline distance (px) for starts")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=10.0, help="px per step of the scripted target")
    ap.add_argument("--kinds", default=",".join(Q.ACTION_KINDS))
    ap.add_argument("--min-disp", type=float, default=5.0, help="real block CoG displacement (px) to score direction")
    ap.add_argument("--ks", default="2")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-gifs", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = Q.setup_device(a.device)
    Q.cpu_threads(a.threads or None)
    t_start = time.time()
    model, _ = Q.load_wm(a.ckpt, dev)
    reader = load_reader(a.reader, dev)
    rng = np.random.default_rng(0)
    kinds = a.kinds.split(",")
    starts = [s for r in a.datasets.split(",") for s in pick_starts(r, a.split, a.n_starts, a.max_dist, rng)]
    S, A, T = len(starts), len(kinds), a.steps
    env = make_env("state")
    real_fr = np.zeros((S, A, T + 1, 96, 96, 3), np.uint8)
    real_st = np.zeros((S, A, T + 1, 5))
    acts = np.zeros((S, A, T, 2), np.float32)
    for i, s in enumerate(starts):
        set_state(env, s)
        g = get_state(env)
        cog0 = Q.block_cog(np.r_[g["agent_xy"], g["block_xy"], g["block_theta"]])
        for k, kind in enumerate(kinds):
            acts[i, k] = Q.scripted_actions(kind, g["agent_xy"], cog0, T, a.speed)
            real_fr[i, k], real_st[i, k] = simulate(env, s, acts[i, k])
    print(f"{S} starts x {A} sequences x {T} steps; real sim done ({time.time() - t_start:.0f}s)", flush=True)
    rr = predict_states(reader, real_fr.reshape(-1, 96, 96, 3), dev).reshape(S, A, T + 1, 5)
    od = Q.out_dir(a.ckpt)
    tag = a.tag or f"T{T}"
    out = {
        "meta": {
            "ckpt": rel(a.ckpt),
            "kinds": kinds,
            "steps": T,
            "speed": a.speed,
            "min_disp": a.min_disp,
            "seeds": a.seeds,
            "starts": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()} for s in starts],
            "context": "4 copies of the sim-rendered start frame, hold actions (zero velocity, as after set_state)",
        },
        "results": {},
    }
    rows = []
    true_cog = Q.block_cog(real_st)
    d_true = true_cog[:, :, -1] - true_cog[:, :, 0]
    dth_true = real_st[:, :, -1, 4] - real_st[:, :, 0, 4]
    rr_cog = Q.block_cog(rr)
    d_rr = rr_cog[:, :, -1] - rr_cog[:, :, 0]
    for K in [int(x) for x in a.ks.split(",")]:
        wm_fr = np.zeros((a.seeds, S, A, T, 96, 96, 3), np.uint8)
        wm_xy = np.zeros((a.seeds, S, A, T, 2))
        ctx = np.repeat(real_fr[:, :, :1], 4, 2).reshape(S * A, 4, 96, 96, 3)
        ctx_a = np.repeat(real_st[:, :, :1, :2], 3, 2).reshape(S * A, 3, 2).astype(np.float32)
        for sd in range(a.seeds):
            g = torch.Generator(device=dev).manual_seed(sd)
            f, xy = imagine(model, ctx, ctx_a, acts.reshape(S * A, T, 2), euler_steps=K, generator=g)
            wm_fr[sd], wm_xy[sd] = f.reshape(S, A, T, 96, 96, 3), xy.reshape(S, A, T, 2)
        wr = predict_states(reader, wm_fr.reshape(-1, 96, 96, 3), dev).reshape(a.seeds, S, A, T, 5)
        wr_cog = Q.block_cog(wr)
        d_wm = wr_cog[:, :, :, -1] - rr_cog[None, :, :, 0]
        dth_wm = wr[:, :, :, -1, 4] - rr[None, :, :, 0, 4]
        moved = np.linalg.norm(d_true, axis=-1) > a.min_disp
        cos_wm = Q.cosine(d_wm, d_true[None])
        cos_rr = Q.cosine(d_rr, d_true)
        mag_wm = np.linalg.norm(d_wm, axis=-1) / np.maximum(np.linalg.norm(d_true, axis=-1), 1e-6)
        mag_rr = np.linalg.norm(d_rr, axis=-1) / np.maximum(np.linalg.norm(d_true, axis=-1), 1e-6)
        fin = Q.pose_errors(wr[:, :, :, -1], real_st[None, :, :, -1])
        fin_rr = Q.pose_errors(rr[:, :, -1], real_st[:, :, -1])
        head_err = np.linalg.norm(wm_xy[:, :, :, -1] - real_st[None, :, :, -1, :2], axis=-1)
        moved_wm = np.linalg.norm(d_wm, axis=-1) > a.min_disp
        per_kind = {}
        for k, kind in enumerate(kinds):
            m = moved[:, k]
            per_kind[kind] = {
                "n_starts": S,
                "n_block_moved_real": int(m.sum()),
                "real_disp_px": Q.mean_sd(np.linalg.norm(d_true[:, k], axis=-1)),
                "wm_disp_px": Q.mean_sd(np.linalg.norm(d_wm[:, :, k], axis=-1).mean(0)),
                "cos_wm": Q.mean_sd(cos_wm[:, m, k].mean(0)) if m.any() else None,
                "cos_reader_real": Q.mean_sd(cos_rr[m, k]) if m.any() else None,
                "mag_ratio_wm_median": float(np.median(mag_wm[:, m, k].mean(0))) if m.any() else None,
                "mag_ratio_reader_real_median": float(np.median(mag_rr[m, k])) if m.any() else None,
                "moved_agreement": float((moved_wm[:, :, k] == m[None]).mean()),
                "dtheta_err_deg": Q.mean_sd(Q.wrap_deg(dth_wm[:, :, k] - dth_true[None, :, k]).mean(0)),
                "final_block_px": Q.mean_sd(fin["block_px"][:, :, k].mean(0)),
                "final_angle_deg": Q.mean_sd(fin["angle_deg"][:, :, k].mean(0)),
                "final_agent_px_reader": Q.mean_sd(fin["agent_px"][:, :, k].mean(0)),
                "final_agent_px_head": Q.mean_sd(head_err[:, :, k].mean(0)),
                "floor_final_block_px": Q.mean_sd(fin_rr["block_px"][:, k]),
                "floor_final_agent_px": Q.mean_sd(fin_rr["agent_px"][:, k]),
            }
        mv = moved[None].repeat(a.seeds, 0)
        overall = {
            "cos_wm_moved": Q.mean_sd(cos_wm[mv]),
            "cos_reader_real_moved": Q.mean_sd(cos_rr[moved]),
            "mag_ratio_wm_median": float(np.median(mag_wm[mv])) if mv.any() else None,
            "frac_cos_gt_0.7": float((cos_wm[mv] > 0.7).mean()) if mv.any() else None,
            "moved_agreement": float((moved_wm == mv).mean()),
            "n_moved_real": int(moved.sum()),
        }
        div = {}
        for name, wv, rv in (
            ("block_cog", wr_cog[:, :, :, -1], true_cog[:, :, -1]),
            ("agent", wr[:, :, :, -1, :2], real_st[:, :, -1, :2]),
        ):
            Dw = Q.pairwise_dist(wv).mean((0, 1))
            Dr = Q.pairwise_dist(rv).mean(0)
            iu = np.triu_indices(A, 1)
            div[name] = {
                "wm": Dw.round(2).tolist(),
                "real": Dr.round(2).tolist(),
                "corr_offdiag": float(np.corrcoef(Dw[iu], Dr[iu])[0, 1]),
                "wm_mean_offdiag": float(Dw[iu].mean()),
                "real_mean_offdiag": float(Dr[iu].mean()),
            }
        lw = wm_fr[:, :, :, -1].astype(np.float32)
        lr = real_fr[:, :, -1].astype(np.float32)
        div["pixel_mad"] = {
            "wm": np.abs(lw[:, :, :, None] - lw[:, :, None]).mean((0, 1, 4, 5, 6)).round(2).tolist(),
            "real": np.abs(lr[:, :, None] - lr[:, None]).mean((0, 3, 4, 5)).round(2).tolist(),
        }
        out["results"][K] = {
            "per_kind": per_kind,
            "overall": overall,
            "divergence": div,
            "wm_agent_seed_spread_px": float(
                np.linalg.norm(wr[:, :, :, -1, :2] - wr[:, :, :, -1, :2].mean(0), axis=-1).mean()
            ),
        }
        for i, s in enumerate(starts):
            for k, kind in enumerate(kinds):
                for sd in range(a.seeds):
                    rows.append(
                        {
                            "K": K,
                            "dataset": s["dataset"],
                            "episode": s["episode"],
                            "row": s["row"],
                            "kind": kind,
                            "seed": sd,
                            "real_dx": d_true[i, k, 0],
                            "real_dy": d_true[i, k, 1],
                            "wm_dx": d_wm[sd, i, k, 0],
                            "wm_dy": d_wm[sd, i, k, 1],
                            "rr_dx": d_rr[i, k, 0],
                            "rr_dy": d_rr[i, k, 1],
                            "cos_wm": cos_wm[sd, i, k],
                            "mag_wm": mag_wm[sd, i, k],
                            "final_block_px": fin["block_px"][sd, i, k],
                            "final_angle_deg": fin["angle_deg"][sd, i, k],
                            "final_agent_px_reader": fin["agent_px"][sd, i, k],
                            "final_agent_px_head": head_err[sd, i, k],
                        }
                    )
        for i in sorted(set(np.linspace(0, S - 1, min(a.n_gifs, S)).round().astype(int))):
            sep = np.full((A, T + 1, 96, 2, 3), 255, np.uint8)
            wmseq = np.concatenate([real_fr[i, :, :1], wm_fr[0, i]], 1)
            grid = np.concatenate([real_fr[i], sep, wmseq], 3)
            grid = np.concatenate(list(np.concatenate([grid, np.full((A, T + 1, 2, 194, 3), 255, np.uint8)], 2)), 1)
            Q.save_gif(
                od / "gifs" / f"control_{starts[i]['dataset']}_row{starts[i]['row']}_K{K}_{tag}.gif", Q.upscale(grid, 2)
            )
        print(f"\nK={K}  overall: " + json.dumps(overall))
        print(
            f"  {'kind':13s} {'moved':>5s} {'real_disp':>12s} {'wm_disp':>12s} {'cos_wm':>12s} {'cos_rr':>12s} "
            f"{'mag_wm':>7s} {'agree':>6s} {'agent_rd':>12s} {'agent_head':>12s}"
        )
        for kind, d in per_kind.items():
            print(
                f"  {kind:13s} {d['n_block_moved_real']:5d} {fmt(d['real_disp_px']):>12s} {fmt(d['wm_disp_px']):>12s} "
                f"{fmt(d['cos_wm']):>12s} {fmt(d['cos_reader_real']):>12s} {str(round(d['mag_ratio_wm_median'], 2)) if d['mag_ratio_wm_median'] is not None else '-':>7s} "
                f"{d['moved_agreement']:6.2f} {fmt(d['final_agent_px_reader']):>12s} {fmt(d['final_agent_px_head']):>12s}"
            )
        for name in ("block_cog", "agent"):
            print(
                f"  divergence[{name}]: corr(WM, real) offdiag = {div[name]['corr_offdiag']:.3f}, "
                f"mean offdiag WM {div[name]['wm_mean_offdiag']:.1f} px vs real {div[name]['real_mean_offdiag']:.1f} px"
            )
    out["meta"]["seconds"] = time.time() - t_start
    out["meta"]["peak_vram_gb"] = Q.peak_vram_gb(dev)
    (od / f"control_{tag}.json").write_text(json.dumps(out, indent=1))
    with open(od / f"control_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {od}  ({out['meta']['seconds']:.0f}s, peak VRAM {out['meta']['peak_vram_gb']})")


def fmt(d):
    return "-" if d is None or d["mean"] is None else f"{d['mean']:.3g}±{d['sd']:.2g}"


if __name__ == "__main__":
    main()
