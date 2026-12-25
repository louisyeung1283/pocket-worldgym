from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from pwg.data.dataset import load_index, open_frames

SCALE = 256.0


def norm_xy(x):
    return (np.asarray(x, np.float32) / SCALE) - 1.0


def denorm_xy(x):
    return (np.asarray(x, np.float32) + 1.0) * SCALE


class WindowSampler:
    def __init__(self, root, split="train", n_ctx=4, only_episode=None, in_ram=False):
        self.root = Path(root)
        self.n = n_ctx
        self.ep = load_index(self.root)
        st = np.load(self.root / "steps.npz")
        self.agent_pos = st["agent_pos"].astype(np.float32)
        self.action = st["action"].astype(np.float32)
        self.frames = open_frames(self.root)
        if in_ram:
            self.frames = np.ascontiguousarray(self.frames)
        if only_episode is not None:
            eps = [int(only_episode)]
        else:
            eps = json.loads((self.root / "splits.json").read_text())["episodes"][split]
        self.episodes = np.asarray(eps, np.int64)
        self.start = self.ep["obs_from"][self.episodes].astype(np.int64)
        self.length = self.ep["length"][self.episodes].astype(np.int64)
        self._cum = np.concatenate([[0], np.cumsum(self.length)])

    def __len__(self):
        return int(self._cum[-1])

    def _gather(self, s, t):
        off = np.arange(-self.n + 1, 1)
        idx = t[:, None] + off[None]
        pad = idx < 0
        rows = s[:, None] + np.maximum(idx, 0)
        obs = self.frames[rows.ravel()].reshape(len(s), self.n, *self.frames.shape[1:])
        act = self.action[rows]
        hold = self.agent_pos[s][:, None, :].repeat(self.n, 1)
        act = np.where(pad[..., None], hold, act)
        nxt = self.frames[s + t + 1]
        return {"obs": obs, "act": norm_xy(act), "next": nxt, "next_state": norm_xy(self.agent_pos[s + t + 1])}

    def sample(self, B, rng):
        i = rng.integers(0, len(self), size=B)
        k = np.searchsorted(self._cum, i, side="right") - 1
        order = np.argsort(self.start[k] + (i - self._cum[k]))
        k, i = k[order], i[order]
        return self._gather(self.start[k], i - self._cum[k])

    def sample_seq(self, B, rng, R):
        """Window at t plus R future targets: fut_act are actions t+1..t+R-1, targets frames/states t+1..t+R."""
        ok = np.maximum(self.length - R + 1, 0)
        cum = np.concatenate([[0], np.cumsum(ok)])
        i = rng.integers(0, cum[-1], size=B)
        k = np.searchsorted(cum, i, side="right") - 1
        s, t = self.start[k], i - cum[k]
        b = self._gather(s, t)
        off = np.arange(1, R + 1)
        rows = s[:, None] + t[:, None] + off[None]
        b["fut_act"] = norm_xy(self.action[rows[:, :-1]])
        b["targets"] = self.frames[rows.ravel()].reshape(B, R, *self.frames.shape[1:])
        b["target_states"] = norm_xy(self.agent_pos[rows])
        return b

    def episode(self, j):
        s, L = int(self.start[j]), int(self.length[j])
        return {
            "frames": self.frames[s : s + L + 1],
            "action": self.action[s : s + L],
            "agent_pos": self.agent_pos[s : s + L + 1],
            "row0": s,
            "episode": int(self.episodes[j]),
        }


class MixSampler:
    """Samples windows from several datasets in proportion to their size (or given weights)."""

    def __init__(self, roots, split="train", n_ctx=4, weights=None):
        self.parts = [WindowSampler(r, split, n_ctx) for r in roots]
        w = np.array(weights if weights else [len(p) for p in self.parts], float)
        self.w = w / w.sum()
        self.n = n_ctx
        self.episodes = self.parts[0].episodes

    def __len__(self):
        return sum(len(p) for p in self.parts)

    def episode(self, j):
        return self.parts[0].episode(j)

    def sample(self, B, rng):
        c = rng.multinomial(B, self.w)
        bs = [p.sample(int(k), rng) for p, k in zip(self.parts, c) if k > 0]
        return {k: np.concatenate([b[k] for b in bs]) for k in bs[0]}

    def sample_seq(self, B, rng, R):
        c = rng.multinomial(B, self.w)
        bs = [p.sample_seq(int(k), rng, R) for p, k in zip(self.parts, c) if k > 0]
        return {k: np.concatenate([b[k] for b in bs]) for k in bs[0]}


def make_sampler(root, split="train", n_ctx=4, only_episode=None, weights=None):
    from pathlib import Path as _P

    base = _P(__file__).resolve().parents[2]
    if isinstance(root, (list, tuple)):
        return MixSampler([base / r for r in root], split, n_ctx, weights)
    return WindowSampler(base / root, split, n_ctx, only_episode=only_episode)


def frames_to_tensor(fr, dev):
    x = torch.from_numpy(np.ascontiguousarray(fr)).to(dev)
    return x.permute(0, 3, 1, 2).float().div(127.5).sub(1)


def tensor_to_frames(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def imagine(model, ctx_frames, ctx_actions, actions, euler_steps=2, generator=None):
    """Autoregressive rollout."""
    from pwg.wm.model import sample_next

    dev = next(model.parameters()).device
    B, n = ctx_frames.shape[:2]
    win = frames_to_tensor(ctx_frames.reshape(B * n, *ctx_frames.shape[2:]), dev).reshape(
        B, n * 3, *ctx_frames.shape[2:4]
    )
    acts = torch.from_numpy(norm_xy(ctx_actions)).to(dev)
    out_f, out_s = [], []
    for t in range(actions.shape[1]):
        a_t = torch.from_numpy(norm_xy(actions[:, t : t + 1])).to(dev)
        acts = torch.cat([acts, a_t], 1)[:, -n:]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            x, s = sample_next(model, win, acts, steps=euler_steps, generator=generator)
        x = x.float()
        win = torch.cat([win[:, 3:], x], 1)
        out_f.append(tensor_to_frames(x))
        if s is not None:
            out_s.append(denorm_xy(s.float().cpu().numpy()))
    return np.stack(out_f, 1), (np.stack(out_s, 1) if out_s else None)


def rollout_open_loop(model, sampler, path, dev="cuda", steps=50, euler_steps=2, n_eps=4, t0=None):
    rng = np.random.default_rng(123)
    js = rng.choice(len(sampler.episodes), size=min(n_eps, len(sampler.episodes)), replace=False)
    n = sampler.n
    rows = []
    for j in js:
        e = sampler.episode(j)
        L = len(e["action"])
        start = n - 1 if t0 is None else t0
        if start < n - 1:
            raise ValueError(f"t0 ({start}) must be >= n_ctx - 1 ({n - 1})")
        T = min(steps, L - start)
        ctx = e["frames"][start - n + 1 : start + 1][None]
        ctx_a = e["action"][start - n + 1 : start][None]
        fut_a = e["action"][start : start + T][None]
        pred, _ = imagine(model, ctx, ctx_a, fut_a, euler_steps=euler_steps)
        gt = e["frames"][start + 1 : start + 1 + T]
        rows.append(np.concatenate([gt, pred[0]], 2))
    T = min(r.shape[0] for r in rows)
    grid = np.concatenate([r[:T] for r in rows], 1)
    grid = np.repeat(np.repeat(grid, 2, 1), 2, 2)
    imageio.mimsave(path, list(grid), duration=0.1, loop=0)
    return path
