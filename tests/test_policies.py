"""Fast CPU tests: pretrained PushT policies load, give [B, 2] actions, and seeded noise is per-episode."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pwg.policies import load_policy  # noqa: E402

CONFIGS = ROOT / "configs" / "policies"


def dummy_obs(b: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "pixels": rng.integers(0, 256, size=(b, 96, 96, 3), dtype=np.uint8),
        "agent_pos": rng.uniform(50, 450, size=(b, 2)).astype(np.float64),
    }


@pytest.fixture(scope="module")
def ddim():
    return load_policy(CONFIGS / "diffusion_pusht_ddim10.yaml", device="cpu")


@pytest.fixture(scope="module")
def vqbet():
    return load_policy(CONFIGS / "vqbet_pusht.yaml", device="cpu")


def test_diffusion_ddim_shape_and_sampler(ddim):
    d = ddim.describe()
    assert d["scheduler"] == "DDIMScheduler" and d["num_inference_steps"] == 10
    assert (d["n_obs_steps"], d["horizon"], d["n_action_steps"]) == (2, 16, 8)
    ddim.reset(episode_seeds=[1, 2, 3])
    a = ddim.act(dummy_obs(3))
    assert a.shape == (3, 2) and a.dtype == np.float32 and np.isfinite(a).all()
    assert ddim.n_chunks == 1
    for _ in range(7):
        ddim.act(dummy_obs(3))
    assert ddim.n_chunks == 1
    ddim.act(dummy_obs(3))
    assert ddim.n_chunks == 2


def test_diffusion_ddpm_config_loads():
    pol = load_policy(CONFIGS / "diffusion_pusht_ddpm100.yaml", device="cpu")
    d = pol.describe()
    assert d["scheduler"] == "DDPMScheduler" and d["num_inference_steps"] == 100


def test_vqbet_shape(vqbet):
    d = vqbet.describe()
    assert (d["n_obs_steps"], d["action_chunk_size"]) == (5, 5)
    vqbet.reset(episode_seeds=[1, 2])
    a = vqbet.act(dummy_obs(2))
    assert a.shape == (2, 2) and a.dtype == np.float32 and np.isfinite(a).all()


@pytest.mark.parametrize("which", ["ddim", "vqbet"])
def test_common_random_numbers(which, request):
    pol = request.getfixturevalue(which)
    obs2 = dummy_obs(2, seed=5)
    pol.reset(episode_seeds=[7, 8])
    a_pair = pol.act(obs2)
    pol.reset(episode_seeds=[8])
    a_single = pol.act({k: v[1:2] for k, v in obs2.items()})
    np.testing.assert_allclose(a_single[0], a_pair[1], atol=1e-3)
    pol.reset(episode_seeds=[7, 8])
    np.testing.assert_allclose(pol.act(obs2), a_pair, atol=1e-4)


def test_noise_differs_between_episodes(ddim):
    obs = dummy_obs(1, seed=3)
    two = {k: np.concatenate([v, v]) for k, v in obs.items()}
    ddim.reset(episode_seeds=[100, 101])
    a = ddim.act(two)
    assert not np.allclose(a[0], a[1])
