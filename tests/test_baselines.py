"""Tests for pwg/eval/baselines.py."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pwg.eval.baselines import (  # noqa: E402
    BaselineConfig,
    chunk_distance,
    compute_baselines,
    cumulative_score,
    history_index,
    knn_eta,
    step_score,
)


def test_identical_chunks_give_p_one():
    a = np.random.default_rng(0).uniform(0, 512, (4, 8, 2))
    delta = chunk_distance(a, a)
    assert np.all(delta == 0)
    p = step_score(delta[:, None], np.full((4, 1), 5.0))
    np.testing.assert_allclose(p, 1.0)
    np.testing.assert_allclose(-np.log(np.exp(-1.0)), 1.0)


def test_step_score_values():
    np.testing.assert_allclose(step_score([[3.0]], [[3.0]]), [1.0])
    np.testing.assert_allclose(step_score([[6.0]], [[3.0]]), [math.exp(-1)])
    w = np.exp(-np.array([0.0, 1.0]))
    np.testing.assert_allclose(step_score([[1.0, 4.0]], [[2.0, 2.0]]), [-np.log(np.exp(-w).mean())])
    assert step_score([[100.0]], [[1.0]])[0] < 1e-40


def test_chunk_distance_top_half():
    a = np.zeros((4, 2))
    b = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], float)
    assert chunk_distance(a, b) == pytest.approx(2.5)
    b5 = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], float)
    assert chunk_distance(np.zeros((5, 2)), b5) == pytest.approx(3.0)
    assert chunk_distance(a, b, top_frac=1.0) == pytest.approx(1.5)


def test_cumulative_product():
    C, S = cumulative_score([1.0, 0.5, 1.0, 0.5])
    np.testing.assert_allclose(C, [1, 0.5, 0.5, 0.25])
    assert S == pytest.approx(0.5625)
    C2, S2 = cumulative_score([0.5, 1.0, 1.0, 1.0])
    assert S2 == pytest.approx(0.5) and S2 < S
    assert np.all(np.diff(cumulative_score(np.random.default_rng(1).uniform(0, 1, 50))[0]) <= 0)


def test_history_index_repeats_first_frame():
    np.testing.assert_array_equal(history_index(np.array([0, 1, 5]), 3), [[0, 0, 0], [0, 0, 1], [3, 4, 5]])


def test_knn_eta_quantile_and_exclusion():
    H = 2
    pool_feat = np.array([[0.0], [0.1], [0.2], [5.0]])
    pool_ep = np.array([1, 2, 3, 0])
    offs = np.array([0.0, 10.0, 30.0, 0.0])
    pool_chunks = np.stack([np.tile([[o, 0.0]], (H, 1)) for o in offs])
    eta = knn_eta(
        np.array([[0.0]]), np.array([0]), pool_feat, pool_ep, pool_chunks, k=3, q=1.0, top_frac=0.5, eta_min=1.0
    )
    assert eta[0] == pytest.approx(30.0)
    eta_med = knn_eta(
        np.array([[0.0]]), np.array([0]), pool_feat, pool_ep, pool_chunks, k=3, q=0.5, top_frac=0.5, eta_min=1.0
    )
    assert eta_med[0] == pytest.approx(20.0)
    args = (np.array([[0.0]]), np.array([1]), pool_feat, pool_ep, pool_chunks)
    assert knn_eta(*args, k=2, q=0.0, top_frac=0.5, eta_min=1.0)[0] == pytest.approx(20.0)
    assert knn_eta(*args, k=2, q=0.0, top_frac=0.5, eta_min=1.0, exclude_same_episode=False)[0] == pytest.approx(10.0)
    floor = knn_eta(
        np.array([[0.0]]),
        np.array([9]),
        pool_feat[:2] * 0,
        pool_ep[:2],
        pool_chunks[:2] * 0,
        k=2,
        q=0.5,
        top_frac=0.5,
        eta_min=1.0,
    )
    assert floor[0] == 1.0


class DummySampler:
    def __init__(self, episodes, H=4, offset=0.0, noise=0.0):
        self.horizon, self.eps, self.offset, self.noise = H, episodes, offset, noise
        self.seeds_seen = []

    def prepare(self, ep):
        return ep

    def sample(self, prep, ts, seeds):
        self.seeds_seen += list(seeds)
        out = np.stack([prep["action"][t : t + self.horizon] for t in ts]) + self.offset
        if self.noise:
            out = out + np.stack([np.random.default_rng(s).normal(0, self.noise, (self.horizon, 2)) for s in seeds])
        return out.astype(np.float32)

    def features(self, prep):
        return np.concatenate([prep["images"].reshape(len(prep["state"]), -1)[:, :3].astype(float), prep["state"]], 1)

    def normalize_action(self, a):
        return (np.asarray(a) / 512.0) * 2 - 1


def synthetic_episodes(n=4, T=30, seed=0):
    rng = np.random.default_rng(seed)
    eps = {}
    for e in range(n):
        act = np.cumsum(rng.normal(0, 5, (T, 2)), 0) + 256
        eps[e] = {
            "images": rng.integers(0, 255, (T, 3, 4, 4), dtype=np.uint8),
            "state": (act + rng.normal(0, 1, (T, 2))).astype(np.float32),
            "action": act.astype(np.float32),
        }
    return eps


@pytest.fixture
def cfg():
    return BaselineConfig(samples_per_obs=3, stride=2, batch_size=7, k=3, q=0.9, eta_min_px=1.0, common_horizon=3)


def test_dummy_perfect_policy(cfg):
    eps = synthetic_episodes()
    res = compute_baselines(eps, DummySampler(eps), cfg, log=lambda s: None)
    s = res["summary"]
    assert s["action_mse_px"] == pytest.approx(0, abs=1e-8)
    assert s["cumdev_score_policy_h"] == 1.0 and s["cumdev_score_common_h"] == 1.0
    assert s["n_rows"] == 4 * len(range(0, 30 - 4 + 1, 2)) * 3


def test_dummy_offset_policy(cfg):
    eps = synthetic_episodes()
    res = compute_baselines(eps, DummySampler(eps, offset=3.0), cfg, log=lambda s: None)
    s = res["summary"]
    assert s["action_mse_px"] == pytest.approx(9.0, rel=1e-5)
    assert s["action_mse_norm"] == pytest.approx(9.0 * (2 / 512) ** 2, rel=1e-4)
    assert s["action_mse_first_px"] == pytest.approx(9.0, rel=1e-5)


def test_score_decreases_with_deviation(cfg):
    eps = synthetic_episodes()
    scores = [
        compute_baselines(eps, DummySampler(eps, noise=n), cfg, log=lambda s: None)["summary"]
        for n in (0.0, 20.0, 80.0)
    ]
    S = [x["cumdev_score_policy_h"] for x in scores]
    mse = [x["action_mse_px"] for x in scores]
    assert S[0] == 1.0 and S[0] > S[1] > S[2]
    assert mse[0] < mse[1] < mse[2]


def test_seeds_are_deterministic_and_distinct(cfg):
    eps = synthetic_episodes()
    a, b = DummySampler(eps, noise=5.0), DummySampler(eps, noise=5.0)
    ra = compute_baselines(eps, a, cfg, log=lambda s: None)
    rb = compute_baselines(eps, b, cfg, log=lambda s: None)
    assert ra["summary"] == rb["summary"]
    assert len(set(a.seeds_seen)) == len(a.seeds_seen)


@pytest.fixture(scope="module")
def ep():
    rng = np.random.default_rng(0)
    T = 12
    return {
        "images": rng.integers(0, 256, (T, 3, 96, 96), dtype=np.uint8),
        "state": rng.uniform(50, 450, (T, 2)).astype(np.float32),
        "action": rng.uniform(50, 450, (T, 2)).astype(np.float32),
    }


class TestLeRobot:
    @pytest.mark.parametrize("name", ["diffusion_pusht_ddim10", "vqbet_pusht"])
    def test_matches_rollout_first_action(self, name, ep):
        from pwg.eval.baselines import LeRobotSampler
        from pwg.policies import load_policy

        w = load_policy(ROOT / "configs" / "policies" / f"{name}.yaml", device="cpu")
        s = LeRobotSampler(w)
        chunk = s.sample(s.prepare(ep), np.array([0, 0]), [123, 456])
        assert chunk.shape == (2, s.horizon, 2)
        obs = {
            "pixels": np.stack([ep["images"][0].transpose(1, 2, 0)] * 2),
            "agent_pos": np.stack([ep["state"][0]] * 2),
        }
        w.reset(episode_seeds=[123, 456])
        np.testing.assert_allclose(w.act(obs), chunk[:, 0], atol=1e-3)
        for k in range(1, s.horizon):
            np.testing.assert_allclose(w.act(obs), chunk[:, k], atol=1e-3)
        assert np.abs(chunk[0] - chunk[1]).max() > 0
        import torch

        z = torch.tensor([[[-1.0, -1.0], [0.0, 0.5], [1.0, 1.0]]])
        np.testing.assert_allclose(s.normalize_action(w.post(z).numpy()), z.numpy(), atol=1e-5)

    def test_sampler_changes_samples(self, ep):
        from pwg.eval.baselines import LeRobotSampler
        from pwg.policies import load_policy

        out = {}
        for name in ("diffusion_pusht_ddim10", "diffusion_pusht_ddpm100"):
            s = LeRobotSampler(load_policy(ROOT / "configs" / "policies" / f"{name}.yaml", device="cpu"))
            out[name] = s.sample(s.prepare(ep), np.array([3]), [7])
        assert np.abs(out["diffusion_pusht_ddim10"] - out["diffusion_pusht_ddpm100"]).max() > 1e-2
