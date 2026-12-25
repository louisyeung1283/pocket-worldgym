"""Rollout-free policy scores on held-out lerobot/pusht demos (see docs/baselines.md)."""

from __future__ import annotations

import glob
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def chunk_distance(a: np.ndarray, b: np.ndarray, top_frac: float = 0.5) -> np.ndarray:
    """D(a, b) for chunks [..., H, d]: mean of the largest ceil(top_frac*H) per-step L2 distances."""
    d = np.linalg.norm(np.asarray(a, float) - np.asarray(b, float), axis=-1)
    n = max(1, math.ceil(top_frac * d.shape[-1]))
    return np.sort(d, axis=-1)[..., -n:].mean(-1)


def step_score(delta: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """p = -log(mean_g exp(-w_g)), w = exp(-[delta/eta - 1]_+)."""
    w = np.exp(-np.maximum(np.asarray(delta, float) / np.asarray(eta, float) - 1.0, 0.0))
    return -np.log(np.mean(np.exp(-w), axis=-1))


def cumulative_score(p_t: np.ndarray) -> tuple[np.ndarray, float]:
    """C_t = prod_{u<=t} p_u and S = mean_t C_t."""
    c = np.cumprod(np.asarray(p_t, float))
    return c, float(c.mean()) if len(c) else float("nan")


def knn_eta(
    query_feat: np.ndarray,
    query_ep: np.ndarray,
    pool_feat: np.ndarray,
    pool_ep: np.ndarray,
    pool_chunks: np.ndarray,
    k: int,
    q: float,
    top_frac: float,
    eta_min: float,
    exclude_same_episode: bool = True,
) -> np.ndarray:
    """eta per query: q-quantile of D over distinct pairs of the k nearest pool chunks."""
    iu = np.triu_indices(k, 1)
    out = np.empty(len(query_feat))
    for i, (f, e) in enumerate(zip(query_feat, query_ep)):
        dist = np.linalg.norm(pool_feat - f, axis=1)
        if exclude_same_episode:
            dist = np.where(pool_ep == e, np.inf, dist)
        nn = np.argpartition(dist, k - 1)[:k] if len(dist) > k else np.arange(len(dist))
        nn = nn[np.isfinite(dist[nn])]
        if len(nn) < 2:
            out[i] = eta_min
            continue
        ch = pool_chunks[nn]
        pairs = chunk_distance(ch[:, None], ch[None], top_frac)
        vals = pairs[np.triu_indices(len(nn), 1)] if len(nn) != k else pairs[iu]
        out[i] = max(float(np.quantile(vals, q)), eta_min)
    return out


def heldout_episodes(cfg: dict) -> tuple[list[int], str]:
    for path in sorted(glob.glob(str(ROOT / cfg.get("split_glob", "data/pusht_pert_v1/split*.json")))):
        d = json.loads(Path(path).read_text())
        for key in ("test", "test_episodes"):
            if isinstance(d.get(key), list) and d[key]:
                return [int(x) for x in d[key]], f"{Path(path).relative_to(ROOT)}:{key}"
        demo_ids = d.get("demo_ids")
        if isinstance(demo_ids, dict):
            held = list(demo_ids.get("val", [])) + list(demo_ids.get("test", []))
            if held:
                return sorted(int(x) for x in held), f"{Path(path).relative_to(ROOT)}:demo_ids.val+test"
    return [int(x) for x in cfg["heldout_episodes"]], "configs/baselines.yaml:heldout_episodes"


def load_episodes(
    ep_ids: list[int], repo_id: str = "lerobot/pusht", cache_dir: Path = ROOT / "results" / "baselines" / "cache"
) -> dict[int, dict]:
    """{ep: {"images": uint8 [T,3,96,96], "state": f32 [T,2], "action": f32 [T,2]}}; decoded once, cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, ds = {}, None
    for e in ep_ids:
        f = cache_dir / f"pusht_ep{e:03d}.npz"
        if not f.exists():
            if ds is None:
                from lerobot.datasets import LeRobotDataset

                ds = LeRobotDataset(repo_id)
            meta = ds.meta.episodes
            lo, hi = int(meta["dataset_from_index"][e]), int(meta["dataset_to_index"][e])
            frames = [ds[i] for i in range(lo, hi)]
            assert all(int(s["episode_index"]) == e for s in frames)
            np.savez_compressed(
                f,
                images=np.stack([(s["observation.image"].numpy() * 255).round().astype(np.uint8) for s in frames]),
                state=np.stack([s["observation.state"].numpy() for s in frames]).astype(np.float32),
                action=np.stack([s["action"].numpy() for s in frames]).astype(np.float32),
            )
        z = np.load(f)
        out[e] = {k: z[k] for k in ("images", "state", "action")}
    return out


def history_index(t: np.ndarray, n_obs: int) -> np.ndarray:
    return np.maximum(np.asarray(t)[:, None] + np.arange(-n_obs + 1, 1)[None], 0)


def demo_chunks(actions: np.ndarray, ts: np.ndarray, H: int) -> np.ndarray:
    return np.stack([actions[t : t + H] for t in ts])


def pixel_features(images: np.ndarray, state: np.ndarray, size: int = 24) -> np.ndarray:
    x = torch.as_tensor(images, dtype=torch.float32).mean(1, keepdim=True) / 255.0
    x = torch.nn.functional.adaptive_avg_pool2d(x, size).flatten(1).numpy()
    return np.concatenate([x, state / 512.0], 1)


class LeRobotSampler:
    """Teacher-forced chunk sampling through a pwg PolicyWrapper, with the policy's own sampler and noise."""

    def __init__(self, wrapper):
        from lerobot.processor.normalize_processor import UnnormalizerProcessorStep

        self.w = wrapper
        self.n_obs = wrapper.config.n_obs_steps
        self.horizon = (
            wrapper.config.n_action_steps if wrapper.type == "diffusion" else wrapper.config.action_chunk_size
        )
        self._unnorm = next(s for s in wrapper.post.steps if isinstance(s, UnnormalizerProcessorStep))

    @torch.inference_mode()
    def prepare(self, ep: dict) -> dict:
        n = len(ep["state"])
        b = self.w.pre(
            {
                "observation.image": torch.as_tensor(ep["images"]).float() / 255.0,
                "observation.state": torch.as_tensor(ep["state"]),
                "task": [""] * n,
            }
        )
        return {"image": b["observation.image"], "state": b["observation.state"]}

    @torch.inference_mode()
    def sample(self, prep: dict, ts: np.ndarray, seeds: list[int]) -> np.ndarray:
        idx = torch.as_tensor(history_index(ts, self.n_obs))
        batch = {"observation.state": prep["state"][idx], "observation.images": prep["image"][idx].unsqueeze(2)}
        self.w.reset(episode_seeds=seeds)
        if self.w.type == "diffusion":
            a = self.w.policy.diffusion.generate_actions(batch)
        else:
            with self.w._vqbet_rng():
                a = self.w.policy.vqbet(batch, rollout=True)[:, : self.w.config.action_chunk_size]
        return self.w.post(a).to("cpu").numpy().astype(np.float32)

    @torch.inference_mode()
    def features(self, prep: dict) -> np.ndarray:
        p = self.w.policy
        enc = p.diffusion.rgb_encoder if self.w.type == "diffusion" else p.vqbet.rgb_encoder
        if isinstance(enc, torch.nn.ModuleList):
            enc = enc[0]
        f = torch.cat([enc(prep["image"][i : i + 256]) for i in range(0, len(prep["image"]), 256)])
        return torch.cat([f, prep["state"]], 1).float().cpu().numpy()

    def normalize_action(self, a: np.ndarray) -> np.ndarray:
        dev = next(iter(self._unnorm._tensor_stats["action"].values())).device
        t = torch.as_tensor(a, dtype=torch.float32).to(dev)
        return self._unnorm._normalize_action(t, inverse=False).cpu().numpy()


def _standardize_blocks(f: np.ndarray, n_state: int = 2) -> np.ndarray:
    mu, sd = f.mean(0), f.std(0) + 1e-6
    z = (f - mu) / sd
    d_img = f.shape[1] - n_state
    z[:, :d_img] /= math.sqrt(max(d_img, 1))
    z[:, d_img:] /= math.sqrt(n_state)
    return z


@dataclass
class BaselineConfig:
    samples_per_obs: int = 4
    stride: int = 1
    batch_size: int = 64
    noise_seed_base: int = 7_000_000
    common_horizon: int = 5
    k: int = 8
    q: float = 0.9
    top_frac: float = 0.5
    eta_min_px: float = 1.0
    feature: str = "policy"
    pixel_size: int = 24
    exclude_same_episode: bool = True
    horizon: int | str = "policy"

    @classmethod
    def from_dict(cls, d: dict) -> BaselineConfig:
        flat = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        flat.update({k: v for k, v in (d.get("race") or {}).items() if k in cls.__dataclass_fields__})
        return cls(**flat)


def row_seed(base: int, ep: int, t: int, m: int) -> int:
    return int(base + ep * 100_000 + t * 100 + m)


def compute_baselines(
    episodes: dict[int, dict],
    sampler,
    cfg: BaselineConfig,
    query_eps: list[int] | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Action MSE + cumulative deviation score for one policy."""
    query_eps = list(episodes) if query_eps is None else list(query_eps)
    H_pol = int(sampler.horizon)
    H_race = H_pol if cfg.horizon == "policy" else int(cfg.horizon)
    Hs = {"policy": H_race, "common": min(int(cfg.common_horizon), H_pol)}
    if H_pol < int(cfg.common_horizon):
        log(f"  warning: policy horizon H={H_pol} < common_horizon={cfg.common_horizon}; common_h truncated to {H_pol}")
    M = cfg.samples_per_obs

    preps, feats = {}, {}
    for e, ep in episodes.items():
        prep = sampler.prepare(ep)
        if e in query_eps:
            preps[e] = prep
        feats[e] = (
            sampler.features(prep)
            if cfg.feature == "policy"
            else pixel_features(ep["images"], ep["state"], cfg.pixel_size)
        )
    allf = _standardize_blocks(np.concatenate(list(feats.values())))
    offs = np.cumsum([0] + [len(f) for f in feats.values()])
    zf = {e: allf[offs[i] : offs[i + 1]] for i, e in enumerate(feats)}

    pools = {}
    for name, H in Hs.items():
        pf, pe, pc = [], [], []
        for e, ep in episodes.items():
            ts = np.arange(0, len(ep["action"]) - H + 1)
            pf.append(zf[e][ts])
            pe.append(np.full(len(ts), e))
            pc.append(demo_chunks(ep["action"], ts, H))
        pools[name] = (np.concatenate(pf), np.concatenate(pe), np.concatenate(pc))

    per_ep, rows_all = {}, {"se_px": [], "se_norm": [], "se1_px": [], "se_px_common": []}
    for e in query_eps:
        ep = episodes[e]
        T = len(ep["action"])
        ts = np.arange(0, T - H_pol + 1, cfg.stride)
        tt = np.repeat(ts, M)
        mm = np.tile(np.arange(M), len(ts))
        chunks = np.concatenate(
            [
                sampler.sample(
                    preps[e],
                    tt[i : i + cfg.batch_size],
                    [
                        row_seed(cfg.noise_seed_base, e, t, m)
                        for t, m in zip(tt[i : i + cfg.batch_size], mm[i : i + cfg.batch_size])
                    ],
                )
                for i in range(0, len(tt), cfg.batch_size)
            ]
        ).reshape(len(ts), M, -1, 2)
        assert chunks.shape[2] == H_pol, (chunks.shape, H_pol)
        demo = demo_chunks(ep["action"], ts, H_pol)[:, None]
        se_px = ((chunks - demo) ** 2).mean((-1, -2))
        se_norm = ((sampler.normalize_action(chunks) - sampler.normalize_action(demo)) ** 2).mean((-1, -2))
        Hc = Hs["common"]
        se_c = ((chunks[:, :, :Hc] - demo[:, :, :Hc]) ** 2).mean((-1, -2))
        se1 = ((chunks[:, :, 0] - demo[:, :, 0]) ** 2).mean(-1)
        for k, v in (("se_px", se_px), ("se_norm", se_norm), ("se1_px", se1), ("se_px_common", se_c)):
            rows_all[k].append(v.ravel())

        rec = {
            "T": int(T),
            "n_query": int(len(ts)),
            "mse_px": float(se_px.mean()),
            "mse_norm": float(se_norm.mean()),
            "mse_first_px": float(se1.mean()),
            "mse_px_common": float(se_c.mean()),
        }
        for name, H in Hs.items():
            pf, pe, pc = pools[name]
            eta = knn_eta(
                zf[e][ts],
                np.full(len(ts), e),
                pf,
                pe,
                pc,
                cfg.k,
                cfg.q,
                cfg.top_frac,
                cfg.eta_min_px,
                cfg.exclude_same_episode,
            )
            delta = chunk_distance(chunks[:, :, :H], demo_chunks(ep["action"], ts, H)[:, None], cfg.top_frac)
            p = step_score(delta[..., None], eta[:, None, None]).mean(1)
            C, S = cumulative_score(p)
            rec[f"race_{name}"] = {
                "H": H,
                "S": S,
                "mean_p": float(p.mean()),
                "frac_within_eta": float((delta <= eta[:, None]).mean()),
                "eta_median_px": float(np.median(eta)),
                "delta_median_px": float(np.median(delta)),
                "C_last": float(C[-1]),
            }
        per_ep[int(e)] = rec
        log(f"  ep {e}: T={T} n_query={len(ts)} mse_px={rec['mse_px']:.1f} S={rec['race_policy']['S']:.3f}")

    cat = {k: np.concatenate(v) for k, v in rows_all.items()}
    summ = {
        "n_episodes": len(per_ep),
        "n_rows": int(len(cat["se_px"])),
        "H_policy": H_pol,
        "H_common": Hs["common"],
        "action_mse_px": float(cat["se_px"].mean()),
        "action_mse_norm": float(cat["se_norm"].mean()),
        "action_mse_first_px": float(cat["se1_px"].mean()),
        "action_mse_px_common_h": float(cat["se_px_common"].mean()),
        "action_mse_px_ep_mean": float(np.mean([r["mse_px"] for r in per_ep.values()])),
    }
    for name in Hs:
        s = np.array([r[f"race_{name}"]["S"] for r in per_ep.values()])
        summ[f"cumdev_score_{name}_h"] = float(s.mean())
        summ[f"cumdev_score_{name}_h_sem"] = float(s.std(ddof=1) / math.sqrt(len(s))) if len(s) > 1 else float("nan")
    return {"summary": summ, "per_episode": per_ep, "horizons": Hs}
