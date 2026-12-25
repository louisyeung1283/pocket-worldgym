"""Loader for data/pusht_pert_v1 (schema in docs/data.md)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def open_frames(root: Path) -> np.memmap:
    h = json.loads((Path(root) / "frames.json").read_text())
    return np.memmap(Path(root) / h["file"], dtype=h["dtype"], mode="r", shape=tuple(h["shape"]))


def load_index(root: Path) -> dict:
    with np.load(Path(root) / "episodes.npz") as ep:
        return {k: ep[k] for k in ep.files}


def make_splits(root: Path, cfg: dict) -> dict:
    """Deterministic split."""
    ep = load_index(root)
    rng = np.random.default_rng(int(cfg["seed"]))
    out = {"demo_ids": {}, "reset_seeds": {}, "episodes": {}, "config": dict(cfg)}

    def three_way(items):
        items = np.array(sorted(items))
        perm = rng.permutation(items)
        n_te = int(round(cfg["test_frac"] * len(items)))
        n_va = int(round(cfg["val_frac"] * len(items)))
        return {
            "test": sorted(perm[:n_te].tolist()),
            "val": sorted(perm[n_te : n_te + n_va].tolist()),
            "train": sorted(perm[n_te + n_va :].tolist()),
        }

    out["demo_ids"] = three_way(np.unique(ep["demo_id"][ep["demo_id"] >= 0]))
    out["reset_seeds"] = three_way(np.unique(ep["reset_seed"][ep["reset_seed"] >= 0]))
    for k in ("train", "val", "test"):
        d = set(out["demo_ids"][k])
        s = set(out["reset_seeds"][k])
        sel = [
            i
            for i in range(len(ep["length"]))
            if (ep["demo_id"][i] >= 0 and int(ep["demo_id"][i]) in d)
            or (ep["reset_seed"][i] >= 0 and int(ep["reset_seed"][i]) in s)
        ]
        out["episodes"][k] = sel
    return out


class PushTPertDataset(Dataset):
    def __init__(
        self,
        root,
        split: str | None = "train",
        n_context: int = 4,
        action_pad: str = "hold",
        sources: list[str] | None = None,
        episodes: list[int] | None = None,
    ):
        self.root = Path(root)
        self.n = n_context
        assert action_pad in ("hold", "first", "zero")
        self.action_pad = action_pad
        self.ep = load_index(self.root)
        with np.load(self.root / "steps.npz") as st:
            self.agent_pos = st["agent_pos"]
            self.action = st["action"]
        self._frames = None
        if episodes is None:
            if split is None:
                episodes = list(range(len(self.ep["length"])))
            else:
                episodes = json.loads((self.root / "splits.json").read_text())["episodes"][split]
        if sources is not None:
            names = list(self.ep["source_names"])
            codes = {names.index(s) for s in sources}
            episodes = [e for e in episodes if int(self.ep["source"][e]) in codes]
        self.episodes = np.asarray(episodes, dtype=np.int64)
        lens = self.ep["length"][self.episodes]
        self._cum = np.concatenate([[0], np.cumsum(lens)])

    @property
    def frames(self) -> np.memmap:
        if self._frames is None:
            self._frames = open_frames(self.root)
        return self._frames

    def __len__(self) -> int:
        return int(self._cum[-1])

    def locate(self, i: int) -> tuple[int, int]:
        n = len(self)
        if i < 0:
            i += n
        if i < 0 or i >= n:
            raise IndexError(f"index {i} out of range for dataset of length {n}")
        k = int(np.searchsorted(self._cum, i, side="right") - 1)
        return int(self.episodes[k]), int(i - self._cum[k])

    def __getitem__(self, i: int) -> dict:
        e, t = self.locate(i)
        s = int(self.ep["obs_from"][e])
        idx = np.arange(t - self.n + 1, t + 1)
        pad = idx < 0
        rows = s + np.maximum(idx, 0)
        fr = np.array(self.frames[rows])
        act = self.action[rows].copy()
        if pad.any():
            if self.action_pad == "hold":
                act[pad] = self.agent_pos[s]
            elif self.action_pad == "first":
                act[pad] = self.action[s]
            else:
                act[pad] = 0.0
        nxt = np.array(self.frames[s + t + 1])
        return {
            "context_frames": torch.from_numpy(fr).permute(0, 3, 1, 2).contiguous(),
            "context_actions": torch.from_numpy(act),
            "context_agent_pos": torch.from_numpy(self.agent_pos[rows].copy()),
            "next_frame": torch.from_numpy(nxt).permute(2, 0, 1).contiguous(),
            "next_agent_pos": torch.from_numpy(self.agent_pos[s + t + 1].copy()),
            "pad_mask": torch.from_numpy(pad),
            "episode": e,
            "t": t,
        }
