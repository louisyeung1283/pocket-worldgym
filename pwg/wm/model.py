"""Action-conditioned flow-matching world model."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .blocks import Conv3x3, FourierFeatures, GroupNorm, UNet


@dataclass
class WMConfig:
    img_channels: int = 3
    num_steps_conditioning: int = 4
    action_dim: int = 2
    cond_channels: int = 256
    depths: list[int] = field(default_factory=lambda: [2, 2, 2, 2])
    channels: list[int] = field(default_factory=lambda: [64, 64, 64, 64])
    attn_depths: list[bool] = field(default_factory=lambda: [False, False, False, False])
    state_head: bool = True
    state_dim: int = 2
    patch: int = 1
    action_maps: bool = False
    action_map_sigma: float = 1.5
    predict_delta: bool = False


class FlowWorldModel(nn.Module):
    def __init__(self, cfg: WMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        n = cfg.num_steps_conditioning
        self.time_emb = FourierFeatures(cfg.cond_channels)
        self.act_emb = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n * cfg.action_dim, cfg.cond_channels),
            nn.SiLU(),
            nn.Linear(cfg.cond_channels, cfg.cond_channels),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cfg.cond_channels, cfg.cond_channels),
            nn.SiLU(),
            nn.Linear(cfg.cond_channels, cfg.cond_channels),
        )
        p2 = cfg.patch**2
        extra = n if cfg.action_maps else 0
        self.conv_in = Conv3x3(((n + 1) * cfg.img_channels + extra) * p2, cfg.channels[0])
        self.unet = UNet(cfg.cond_channels, cfg.depths, cfg.channels, cfg.attn_depths)
        self.norm_out = GroupNorm(cfg.channels[0])
        self.conv_out = Conv3x3(cfg.channels[0], cfg.img_channels * p2)
        nn.init.zeros_(self.conv_out.weight)
        if cfg.state_head:
            c = cfg.channels[-1]
            self.state_head = nn.Sequential(
                nn.Linear(c + cfg.cond_channels, 256), nn.SiLU(), nn.Linear(256, cfg.state_dim)
            )
        else:
            self.state_head = None

    def forward(self, x_t: Tensor, t: Tensor, obs: Tensor, act: Tensor):
        act_emb = self.act_emb(act)
        cond = self.cond_proj(self.time_emb(t) + act_emb)
        x = torch.cat((obs, x_t), dim=1)
        if self.cfg.action_maps:
            x = torch.cat(
                (x, action_heatmaps(act, x.shape[-2], x.shape[-1], self.cfg.action_map_sigma).to(x.dtype)), dim=1
            )
        if self.cfg.patch > 1:
            x = F.pixel_unshuffle(x, self.cfg.patch)
        x = self.conv_in(x)
        x, d_outputs, _ = self.unet(x, cond)
        v = self.conv_out(F.silu(self.norm_out(x)))
        if self.cfg.patch > 1:
            v = F.pixel_shuffle(v, self.cfg.patch)
        state = None
        if self.state_head is not None:
            feat = d_outputs[-1][-1].mean(dim=(2, 3))
            state = self.state_head(torch.cat((feat, act_emb), dim=1))
        return v, state


def action_heatmaps(act: Tensor, h: int, w: int, sigma: float) -> Tensor:
    """act (B,n,2) normalised to [-1,1] over the 512-px workspace -> (B,n,h,w) Gaussian blobs at the target pixel."""
    col = (act[..., 0] + 1) * (w / 2) - 0.5
    row = (act[..., 1] + 1) * (h / 2) - 0.5
    ys = torch.arange(h, device=act.device, dtype=torch.float32).view(1, 1, h, 1)
    xs = torch.arange(w, device=act.device, dtype=torch.float32).view(1, 1, 1, w)
    d2 = (ys - row[..., None, None].float()) ** 2 + (xs - col[..., None, None].float()) ** 2
    return torch.exp(-d2 / (2 * sigma**2)) * 2 - 1


def flow_matching_loss(
    model: FlowWorldModel,
    obs: Tensor,
    act: Tensor,
    next_obs: Tensor,
    next_state: Tensor | None = None,
    logit_normal: bool = True,
    state_weight: float = 0.1,
):
    """x0 ~ N(0,I), x1 = next frame in [-1,1], x_t = (1-t) x0 + t x1, target v = x1 - x0."""
    b = next_obs.shape[0]
    if model.cfg.predict_delta:
        next_obs = (next_obs - obs[:, -model.cfg.img_channels :]) * 0.5
    x0 = torch.randn_like(next_obs)
    if logit_normal:
        t = torch.sigmoid(torch.randn(b, device=next_obs.device))
    else:
        t = torch.rand(b, device=next_obs.device)
    tt = t.view(b, 1, 1, 1)
    x_t = (1 - tt) * x0 + tt * next_obs
    v, state = model(x_t, t, obs, act)
    loss_img = F.mse_loss(v.float(), (next_obs - x0).float())
    loss = loss_img
    logs = {"loss_img": loss_img.detach()}
    if state is not None and next_state is not None:
        loss_state = F.mse_loss(state.float(), next_state.float())
        loss = loss + state_weight * loss_state
        logs["loss_state"] = loss_state.detach()
    return loss, logs


@torch.no_grad()
def sample_next(
    model: FlowWorldModel, obs: Tensor, act: Tensor, steps: int = 2, generator: torch.Generator | None = None
):
    """Euler sampler with ``steps`` steps from t=0 (noise) to t=1 (data)."""
    b, _, h, w = obs.shape
    c = model.cfg.img_channels
    x = torch.randn((b, c, h, w), device=obs.device, dtype=obs.dtype, generator=generator)
    dt = 1.0 / steps
    state = None
    for i in range(steps):
        t = torch.full((b,), i * dt, device=obs.device, dtype=obs.dtype)
        v, s = model(x, t, obs, act)
        if state is None:
            state = s
        x = x + dt * v
    if model.cfg.predict_delta:
        x = obs[:, -c:] + 2 * x
    return x.clamp(-1, 1), state


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
