"""World-model fidelity and controllability metrics."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from pwg.reader.coverage import cog_from_origin, coverage_from_pose
from pwg.wm.model import FlowWorldModel, WMConfig

ROOT = Path(__file__).resolve().parents[2]


def setup_device(name: str) -> torch.device:
    dev = torch.device(name)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    return dev


def peak_vram_gb(dev) -> float | None:
    return torch.cuda.max_memory_allocated() / 1024**3 if torch.device(dev).type == "cuda" else None


def load_wm(ckpt, dev):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = FlowWorldModel(WMConfig(**sd["cfg"]["model"]))
    m.load_state_dict(sd["ema"])
    return m.to(dev).eval(), {**sd["cfg"], "_step": sd.get("step")}


def ckpt_name(ckpt) -> str:
    p = Path(ckpt)
    return f"{p.parent.name}_{p.stem}"


def out_dir(ckpt) -> Path:
    d = ROOT / "results" / "wm_quality" / ckpt_name(ckpt)
    d.mkdir(parents=True, exist_ok=True)
    return d


def psnr(a, b) -> np.ndarray:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    m = ((a - b) ** 2).reshape(len(a), -1).mean(1)
    return 10 * np.log10(255.0**2 / np.maximum(m, 1e-8))


def ssim(a, b) -> np.ndarray:
    from skimage.metrics import structural_similarity

    return np.array([structural_similarity(x, y, channel_axis=-1, data_range=255) for x, y in zip(a, b)])


def true_states(agent_pos, block_pose) -> np.ndarray:
    """(N,2),(N,3) -> (N,5) [ax, ay, bx, by, theta] in the reader's convention."""
    return np.concatenate([np.asarray(agent_pos, np.float64), np.asarray(block_pose, np.float64)], -1)


def wrap_deg(d):
    return np.abs(np.rad2deg(np.angle(np.exp(1j * np.asarray(d, np.float64)))))


def pose_errors(pred, true) -> dict:
    p, t = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    cp = coverage_from_pose(p[..., 2:4].reshape(-1, 2), p[..., 4].reshape(-1)).reshape(p.shape[:-1])
    ct = coverage_from_pose(t[..., 2:4].reshape(-1, 2), t[..., 4].reshape(-1)).reshape(t.shape[:-1])
    return {
        "block_px": np.linalg.norm(p[..., 2:4] - t[..., 2:4], axis=-1),
        "angle_deg": wrap_deg(p[..., 4] - t[..., 4]),
        "agent_px": np.linalg.norm(p[..., 0:2] - t[..., 0:2], axis=-1),
        "cov_abs": np.abs(cp - ct),
        "cov_pred": cp,
        "cov_true": ct,
    }


def running_max_err(cov_pred, cov_true, valid) -> np.ndarray:
    """|max_{s<=h} cov_pred - max_{s<=h} cov_true| over the time axis (last), ignoring invalid steps."""
    cp = np.where(valid, cov_pred, -np.inf)
    ct = np.where(valid, cov_true, -np.inf)
    out = np.abs(np.maximum.accumulate(cp, -1) - np.maximum.accumulate(ct, -1))
    return np.where(valid, out, np.nan)


def mean_sd(x) -> dict:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "n": int(len(x))}


def block_cog(states) -> np.ndarray:
    s = np.asarray(states, np.float64)
    return cog_from_origin(s[..., 2:4], s[..., 4])


def cosine(a, b, eps=1e-9) -> np.ndarray:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), eps)


def pairwise_dist(x) -> np.ndarray:
    """(..., A, D) -> (..., A, A) Euclidean distances."""
    x = np.asarray(x, np.float64)
    return np.linalg.norm(x[..., :, None, :] - x[..., None, :, :], axis=-1)


def scripted_actions(kind: str, agent0, cog0, T: int, speed: float = 10.0) -> np.ndarray:
    """Absolute PD targets (T,2) for a named scripted sequence, starting from the agent position."""
    a0 = np.asarray(agent0, np.float64)
    k = np.arange(1, T + 1)[:, None]
    dirs = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
    if kind in dirs:
        out = a0 + k * speed * np.asarray(dirs[kind], np.float64)
    elif kind == "stay":
        out = np.repeat(a0[None], T, 0)
    elif kind == "toward_block":
        u = np.asarray(cog0, np.float64) - a0
        out = a0 + k * speed * u / max(np.linalg.norm(u), 1e-6)
    elif kind == "rotate":
        c = np.asarray(cog0, np.float64)
        r = max(np.linalg.norm(a0 - c), 1.0)
        ph = np.arctan2(a0[1] - c[1], a0[0] - c[0]) + k[:, 0] * speed / r
        out = c + r * np.stack([np.cos(ph), np.sin(ph)], -1)
    else:
        raise ValueError(kind)
    return np.clip(out, 0, 512).astype(np.float32)


ACTION_KINDS = ("stay", "left", "right", "up", "down", "toward_block", "rotate")


def agent_block_distance(agent_xy, block_pose) -> np.ndarray:
    """Distance (px) from agent centre to the block T polygon (0 inside)."""
    import shapely

    from pwg.reader.coverage import t_world_vertices

    a, b = np.asarray(agent_xy, np.float64), np.asarray(block_pose, np.float64)
    v = t_world_vertices(b[:, :2], b[:, 2])
    pts = shapely.points(a)
    d = [shapely.distance(shapely.polygons(np.concatenate([v[:, i], v[:, i, :1]], 1)), pts) for i in range(2)]
    return np.minimum(*d)


def upscale(fr, s=3):
    return np.repeat(np.repeat(fr, s, -3), s, -2)


def save_gif(path, frames, fps=10):
    import imageio.v2 as imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, list(frames), duration=1.0 / fps, loop=0)


def cpu_threads(n: int | None = None):
    torch.set_num_threads(n or max(1, min(8, (os.cpu_count() or 4) // 2)))
