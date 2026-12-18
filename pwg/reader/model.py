"""Pose reader: 96x96 Push-T frame(s) -> block pose + agent position."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pwg.reader.coverage import T_COG, WORLD_SIZE

HALF = WORLD_SIZE / 2


def encode_states(states: np.ndarray, dtype=np.float32) -> np.ndarray:
    """(N, 5) [ax, ay, bx, by, theta] -> (N, 6) normalized targets."""
    s = np.asarray(states, dtype=np.float64)
    th = s[:, 4]
    c, sn = np.cos(th), np.sin(th)
    cog = s[:, 2:4] + np.stack([c * T_COG[0] - sn * T_COG[1], sn * T_COG[0] + c * T_COG[1]], -1)
    return np.concatenate([(cog - HALF) / HALF, sn[:, None], c[:, None], (s[:, 0:2] - HALF) / HALF], 1).astype(dtype)


def decode(y) -> np.ndarray:
    """(N, 6) normalized predictions -> (N, 5) [ax, ay, bx, by, theta]."""
    y = np.asarray(y, dtype=np.float64)
    th = np.arctan2(y[:, 2], y[:, 3])
    c, sn = np.cos(th), np.sin(th)
    cog = y[:, 0:2] * HALF + HALF
    org = cog - np.stack([c * T_COG[0] - sn * T_COG[1], sn * T_COG[0] + c * T_COG[1]], -1)
    return np.concatenate([y[:, 4:6] * HALF + HALF, org, th[:, None]], 1)


@dataclass
class ReaderConfig:
    widths: list = field(default_factory=lambda: [32, 64, 128, 192])
    blocks: int = 2
    stem_stride: int = 1
    in_frames: int = 1
    head_ch: int = 32
    hidden: int = 256


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = (
            nn.Identity()
            if (cin == cout and stride == 1)
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(8, cout))
        )

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        return F.silu(self.n2(self.c2(h)) + self.skip(x))


class PoseReader(nn.Module):
    def __init__(self, cfg: ReaderConfig | None = None):
        super().__init__()
        cfg = cfg or ReaderConfig()
        self.cfg = cfg
        w = cfg.widths
        self.stem = nn.Sequential(
            nn.Conv2d(3 * cfg.in_frames + 2, w[0], 3, cfg.stem_stride, 1, bias=False), nn.GroupNorm(8, w[0]), nn.SiLU()
        )
        layers, cin = [], w[0]
        for cout in w:
            for b in range(cfg.blocks):
                layers.append(Block(cin, cout, 2 if b == 0 else 1))
                cin = cout
        self.body = nn.Sequential(*layers)
        res = 96 // cfg.stem_stride // 2 ** len(w)
        self.reduce = nn.Conv2d(cin, cfg.head_ch, 1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(cfg.head_ch * res * res, cfg.hidden), nn.SiLU(), nn.Linear(cfg.hidden, 6)
        )

    def forward(self, x):
        """x: (B, 3*in_frames, 96, 96) float in [0, 1]."""
        B, _, H, W = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        x = torch.cat([x * 2 - 1, xx.expand(B, 1, H, W), yy.expand(B, 1, H, W)], 1)
        return self.head(F.silu(self.reduce(self.body(self.stem(x)))))


def count_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def frames_to_tensor(frames_uint8, device) -> torch.Tensor:
    """(B, 96, 96, 3*k) or (B, 96, 96, 3) uint8 numpy/tensor -> (B, C, 96, 96) float [0, 1]."""
    t = torch.as_tensor(np.asarray(frames_uint8)).to(device, non_blocking=True)
    return t.permute(0, 3, 1, 2).float().div_(255.0)


def _gauss_kernels(sigma: torch.Tensor, r: int = 3) -> torch.Tensor:
    xs = torch.arange(-r, r + 1, device=sigma.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (xs[None] / sigma[:, None].clamp_min(1e-3)) ** 2)
    return k / k.sum(1, keepdim=True)


def augment(x: torch.Tensor, strength: float = 1.0, gen: torch.Generator | None = None) -> torch.Tensor:
    """World-model-artifact augmentation on (B, C, H, W) in [0, 1]: blur, down-up resampling, colour jitter, noise."""
    if strength <= 0:
        return x
    B, C, H, W = x.shape
    dev = x.device

    def rnd(*shape):
        return torch.rand(*shape, device=dev, generator=gen)

    blur = (rnd(B) < 0.5 * strength).float()
    sigma = (0.3 + 0.9 * rnd(B)) * blur + 1e-3 * (1 - blur)
    k = _gauss_kernels(sigma).repeat_interleave(C, 0)
    r = k.shape[1] // 2
    xg = x.reshape(1, B * C, H, W)
    xg = F.conv2d(F.pad(xg, (r, r, 0, 0), mode="replicate"), k[:, None, None, :], groups=B * C)
    xg = F.conv2d(F.pad(xg, (0, 0, r, r), mode="replicate"), k[:, None, :, None], groups=B * C)
    x = xg.reshape(B, C, H, W)

    if rnd(1).item() < 0.3 * strength:
        s = int(48 + rnd(1).item() * 40)
        x = F.interpolate(
            F.interpolate(x, size=(s, s), mode="bilinear", antialias=True, align_corners=False),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )

    gain = 1 + 0.05 * strength * (2 * rnd(B, C, 1, 1) - 1)
    bias = 0.04 * strength * (2 * rnd(B, 1, 1, 1) - 1)
    contrast = 1 + 0.1 * strength * (2 * rnd(B, 1, 1, 1) - 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * contrast + m
    x = x * gain + bias
    x = x + torch.randn(x.shape, device=dev, generator=gen) * (0.04 * strength * rnd(B, 1, 1, 1))
    return x.clamp_(0, 1)


@torch.no_grad()
def predict_states(model: PoseReader, frames_uint8, device="cpu", batch: int = 512) -> np.ndarray:
    """(N, 96, 96, 3) uint8 -> (N, 5) predicted [ax, ay, bx, by, theta]."""
    model.eval()
    out = []
    use_amp = torch.device(device).type == "cuda"
    for i in range(0, len(frames_uint8), batch):
        x = frames_to_tensor(frames_uint8[i : i + batch], device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out.append(model(x).float().cpu().numpy())
    return decode(np.concatenate(out)) if out else np.zeros((0, 5))


def pose_metrics(pred_states, true_states, near_goal: float = 0.8) -> dict:
    """Reader error metrics from (N, 5) predicted vs true states (512-unit world coords, radians)."""
    from pwg.reader.coverage import coverage_from_pose, success_from_coverage

    p, t = np.asarray(pred_states, np.float64), np.asarray(true_states, np.float64)
    cov_t = coverage_from_pose(t[:, 2:4], t[:, 4])
    cov_p = coverage_from_pose(p[:, 2:4], p[:, 4])
    e = {
        "block_px": np.linalg.norm(p[:, 2:4] - t[:, 2:4], axis=1),
        "angle_deg": np.abs(np.rad2deg(np.angle(np.exp(1j * (p[:, 4] - t[:, 4]))))),
        "agent_px": np.linalg.norm(p[:, 0:2] - t[:, 0:2], axis=1),
        "coverage_abs": np.abs(cov_p - cov_t),
    }
    st, sp = success_from_coverage(cov_t), success_from_coverage(cov_p)
    subsets = {
        "all": np.ones(len(t), bool),
        f"near_goal_cov>={near_goal}": cov_t >= near_goal,
        "cov_0.9-1.0": cov_t >= 0.9,
        "true_success": st,
    }
    res = {}
    for name, m in subsets.items():
        r = {"n": int(m.sum())}
        if m.any():
            for k, v in e.items():
                r[f"{k}_mean"] = float(v[m].mean())
                r[f"{k}_median"] = float(np.median(v[m]))
                r[f"{k}_p95"] = float(np.quantile(v[m], 0.95))
            r["success_flip_rate"] = float((st[m] != sp[m]).mean())
            r["false_success_rate"] = float((~st[m] & sp[m]).mean())
            r["missed_success_rate"] = float((st[m] & ~sp[m]).mean())
            r["true_success_frac"] = float(st[m].mean())
        res[name] = r
    return res


def load_reader(ckpt, device="cpu") -> PoseReader:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = PoseReader(ReaderConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()
