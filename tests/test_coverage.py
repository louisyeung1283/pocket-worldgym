import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pwg.data.env_utils import get_state, make_env, set_state  # noqa: E402
from pwg.reader.coverage import (  # noqa: E402
    GOAL,
    coverage_from_pose,
    pixels_to_pose,
    pose_to_pixels,
    reward_from_coverage,
    success_from_coverage,
)


def _collect_states(n_seeds=25, steps=20):
    env = make_env("state", seed=0)
    xy, th, cov, rew, term = [], [], [], [], []
    for seed in range(n_seeds):
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            a = np.clip(np.array(env.unwrapped.block.position) + rng.normal(0, 60, 2), 0, 512)
            _, r, te, _, info = env.step(a.astype(np.float32))
            s = get_state(env)
            xy.append(s["block_xy"])
            th.append(s["block_theta"])
            cov.append(info["coverage"])
            rew.append(r)
            term.append(te)
            if te:
                break
    for k in range(60):
        rng = np.random.default_rng(1000 + k)
        st = dict(
            agent_xy=[30.0, 30.0],
            block_xy=GOAL[:2] + rng.normal(0, [15.0, 4.0, 0.7][k % 3], 2),
            block_theta=GOAL[2] + rng.normal(0, [0.3, 0.05, 0.005][k % 3]),
        )
        set_state(env, st)
        _, r, te, _, info = env.step(np.array([30.0, 30.0], dtype=np.float32))
        s = get_state(env)
        xy.append(s["block_xy"])
        th.append(s["block_theta"])
        cov.append(info["coverage"])
        rew.append(r)
        term.append(te)
    env.close()
    return np.array(xy), np.array(th), np.array(cov), np.array(rew), np.array(term)


@pytest.fixture(scope="module")
def states():
    return _collect_states()


def test_analytic_coverage_matches_env(states):
    xy, th, cov, _, _ = states
    assert len(cov) >= 200
    assert (cov > 0).sum() >= 50 and (cov > 0.95).sum() >= 5
    pred = coverage_from_pose(xy, th)
    np.testing.assert_allclose(pred, cov, atol=1e-6, rtol=0)
    for i in range(0, len(cov), 37):
        assert abs(coverage_from_pose(xy[i], th[i]) - cov[i]) < 1e-6


def test_success_and_reward_rules(states):
    _, _, cov, rew, term = states
    np.testing.assert_array_equal(success_from_coverage(cov), term)
    np.testing.assert_allclose(reward_from_coverage(cov), rew, atol=1e-12)
    assert coverage_from_pose(GOAL[:2], GOAL[2]) == pytest.approx(1.0, abs=1e-12)
    assert not success_from_coverage(0.95)


def test_same_seed_reset_is_deterministic():
    def run(seed):
        env = make_env("pixels_agent_pos")
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(123)
        frames, covs = [obs["pixels"]], []
        for _ in range(50):
            obs, _, _, _, info = env.step(rng.uniform(0, 512, 2).astype(np.float32))
            frames.append(obs["pixels"])
            covs.append(info["coverage"])
        st = get_state(env)
        env.close()
        return np.stack(frames), np.array(covs), st

    f1, c1, s1 = run(7)
    f2, c2, s2 = run(7)
    np.testing.assert_array_equal(f1, f2)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(s1["block_xy"], s2["block_xy"])
    f3, _, _ = run(8)
    assert not np.array_equal(f1[0], f3[0])


def test_set_state_roundtrip():
    env = make_env("state", seed=0)
    target = dict(agent_xy=np.array([40.0, 470.0]), block_xy=np.array([300.0, 200.0]), block_theta=1.3)
    set_state(env, target)
    s = get_state(env)
    np.testing.assert_allclose(s["block_xy"], target["block_xy"], atol=1e-9)
    assert s["block_theta"] == pytest.approx(1.3)
    np.testing.assert_allclose(s["agent_xy"], target["agent_xy"])
    assert s["coverage"] == pytest.approx(coverage_from_pose(target["block_xy"], 1.3), abs=1e-9)


def test_pixel_mapping_roundtrip_and_agent_centroid():
    p = np.array([[0.0, 0.0], [512.0, 512.0], [123.4, 456.7]])
    np.testing.assert_allclose(pixels_to_pose(pose_to_pixels(p)), p)
    np.testing.assert_allclose(pose_to_pixels([0.0, 0.0]), [-0.5, -0.5])
    env = make_env("pixels_agent_pos", seed=0)
    rr, cc = np.mgrid[0:96, 0:96]
    rng = np.random.default_rng(0)
    for _ in range(10):
        ag = rng.uniform(40, 470, 2)
        obs, _ = set_state(env, dict(agent_xy=ag, block_xy=[700.0, 700.0], block_theta=0.0))
        img = obs["pixels"].astype(float)
        w = np.clip(img[..., 2] - img[..., 0] - 60, 0, None)
        meas = np.array([(w * cc).sum() / w.sum(), (w * rr).sum() / w.sum()])
        assert np.abs(meas - pose_to_pixels(obs["agent_pos"])).max() < 0.35
