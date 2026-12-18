from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/policies/diff_m_s0/step_0100000"


@pytest.mark.skipif(not CK.exists(), reason="policy checkpoint not available")
def test_action_noise_is_crn_and_scales_linearly():
    from pwg.policies.wrapper import load_policy

    obs = {"pixels": np.full((3, 96, 96, 3), 200, np.uint8), "agent_pos": np.full((3, 2), 256.0, np.float32)}
    seeds = [11, 12, 13]
    acts = {}
    for s in (0, 10, 20):
        w = load_policy(ROOT / f"configs/policies/sanity/knob_noise{s:02d}.yaml", device="cpu")
        w.reset(episode_seeds=seeds)
        acts[s] = np.stack([w.act(obs) for _ in range(3)])
    d10, d20 = acts[10] - acts[0], acts[20] - acts[0]
    inside = (acts[20] > 0) & (acts[20] < 512) & (acts[10] > 0) & (acts[10] < 512)
    assert np.abs(d10).max() > 1.0
    np.testing.assert_allclose(d20[inside], 2 * d10[inside], atol=1e-3)
