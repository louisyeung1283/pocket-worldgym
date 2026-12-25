"""lerobot/pusht demos (read directly from the LeRobot v3.0 cache) and render-and-compare initial block poses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pwg.data.render import PoseRenderer

REPO_ID = "lerobot/pusht"


def dataset_root(repo_id: str = REPO_ID) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from lerobot.utils.constants import HF_LEROBOT_HUB_CACHE

    kw = dict(repo_type="dataset", cache_dir=HF_LEROBOT_HUB_CACHE, revision="v3.0")
    try:
        return Path(snapshot_download(repo_id, local_files_only=True, **kw))
    except LocalEntryNotFoundError:
        return Path(snapshot_download(repo_id, local_files_only=False, **kw))


@dataclass
class Demos:
    state: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    ep_from: np.ndarray
    ep_len: np.ndarray
    frames: np.ndarray | None

    @property
    def n_episodes(self) -> int:
        return len(self.ep_len)

    def episode(self, e: int) -> dict:
        s, n = int(self.ep_from[e]), int(self.ep_len[e])
        out = dict(state=self.state[s : s + n], action=self.action[s : s + n], reward=self.reward[s : s + n])
        if self.frames is not None:
            out["frames"] = self.frames[s : s + n]
        return out


def decode_video(path: Path) -> np.ndarray:
    import av

    out = []
    with av.open(str(path)) as c:
        for f in c.decode(c.streams.video[0]):
            out.append(f.to_ndarray(format="rgb24"))
    return np.stack(out)


def load_demos(with_frames: bool = True, repo_id: str = REPO_ID) -> Demos:
    import pandas as pd

    root = dataset_root(repo_id)
    d = pd.read_parquet(root / "data/chunk-000/file-000.parquet")
    e = pd.read_parquet(root / "meta/episodes/chunk-000/file-000.parquet").sort_values("episode_index")
    assert (e["episode_index"].values == np.arange(len(e))).all()
    assert (d["index"].values == np.arange(len(d))).all()
    assert (e["videos/observation.image/file_index"] == 0).all() and (e["data/file_index"] == 0).all()
    frames = None
    if with_frames:
        frames = decode_video(root / "videos/observation.image/chunk-000/file-000.mp4")
        assert len(frames) == len(d), (len(frames), len(d))
        vid_from = np.round(e["videos/observation.image/from_timestamp"].values * 10).astype(int)
        assert (vid_from == e["dataset_from_index"].values).all()
    return Demos(
        state=np.stack(d["observation.state"].values).astype(np.float64),
        action=np.stack(d["action"].values).astype(np.float64),
        reward=np.asarray(d["next.reward"].values, dtype=np.float64),
        ep_from=e["dataset_from_index"].values.astype(np.int64),
        ep_len=e["length"].values.astype(np.int64),
        frames=frames,
    )


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / max(mse, 1e-12)))


def _block_mask(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.int32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    gray = (np.abs(r - g) < 25) & (np.abs(g - b) < 40) & (b > r - 10)
    return gray & (r < 200) & (r > 60)


def fit_block_pose(frame: np.ndarray, agent_xy, renderer: PoseRenderer, n_theta: int = 72, refine_iters: int = 3):
    """Fit (block_x, block_y, theta) so that renderer(agent_xy, pose) best matches frame (pixel MSE)."""
    from scipy.optimize import minimize

    target = frame.astype(np.float32)

    def loss(p):
        img = renderer.render(agent_xy, p[:2], p[2])
        return float(np.mean((img.astype(np.float32) - target) ** 2))

    m = _block_mask(frame)
    if m.sum() > 5:
        rc = np.argwhere(m).mean(0)
        cen = (rc[::-1] + 0.5) * 512 / frame.shape[0]
    else:
        cen = np.array([256.0, 256.0])
    local_c = np.array([0.0, (3600 * 15 + 2700 * 75) / 6300])
    cands = []
    for th in np.linspace(-np.pi, np.pi, n_theta, endpoint=False):
        c, s = np.cos(th), np.sin(th)
        off = np.array([c * local_c[0] - s * local_c[1], s * local_c[0] + c * local_c[1]])
        for dx in (-12, 0, 12):
            for dy in (-12, 0, 12):
                p = np.array([cen[0] - off[0] + dx, cen[1] - off[1] + dy, th])
                cands.append((loss(p), p))
    cands.sort(key=lambda t: t[0])
    best = None
    for _, p0 in cands[:4]:
        p = p0
        for _ in range(refine_iters):
            simplex = np.stack([p, p + [6.0, 0, 0], p + [0, 6.0, 0], p + [0, 0, 0.08]])
            r = minimize(
                loss,
                p,
                method="Nelder-Mead",
                options=dict(xatol=0.02, fatol=1e-4, initial_simplex=simplex, maxiter=400),
            )
            p = r.x
        if best is None or r.fun < best[0]:
            best = (r.fun, p)
    mse, p = best
    p = p.copy()
    p[2] = (p[2] + np.pi) % (2 * np.pi) - np.pi
    return p, mse


_R: dict = {}


def _fit_init():
    from pwg.data.env_utils import make_env

    _R["renderer"] = PoseRenderer()
    _R["env"] = make_env("state")


def fit_and_replay(job: dict) -> dict:
    """job: e, frames (T,96,96,3), state (T,2), action (T,2), reward (T,), n_theta, refine_iters."""
    from pwg.data.env_utils import set_state

    R, env = _R["renderer"], _R["env"]
    u = env.unwrapped
    frames, state, action = job["frames"], job["state"], job["action"]
    pose, mse = fit_block_pose(frames[0], state[0], R, job["n_theta"], job["refine_iters"])
    fit_img = R.render(state[0], pose[:2], pose[2])
    set_state(env, dict(agent_xy=state[0], block_xy=pose[:2], block_theta=pose[2]))
    T = len(action)
    cov = np.empty(T)
    ps = np.empty(T)
    agent_err = np.empty(T)
    for t in range(T):
        ps[t] = psnr(u._render(), frames[t])
        agent_err[t] = np.abs(np.asarray(u.agent.position) - state[t]).max()
        u.step(action[t].astype(np.float32))
        cov[t] = u._get_coverage()
    return dict(
        e=job["e"],
        pose=pose,
        mse=mse,
        psnr0=psnr(fit_img, frames[0]),
        fit_img=fit_img,
        replay_cov=cov,
        replay_psnr=ps,
        agent_err=agent_err,
    )
