import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pwg.wm.model import FlowWorldModel, WMConfig, count_params, flow_matching_loss, sample_next  # noqa: E402


def test_shapes_and_params():
    cfg = WMConfig()
    m = FlowWorldModel(cfg)
    b = 2
    obs = torch.randn(b, 12, 96, 96)
    act = torch.randn(b, 4, 2)
    xt = torch.randn(b, 3, 96, 96)
    v, s = m(xt, torch.rand(b), obs, act)
    assert v.shape == (b, 3, 96, 96)
    assert s.shape == (b, 2)
    assert 1e6 < count_params(m) < 2e7


def test_actions_change_output():
    torch.manual_seed(0)
    m = FlowWorldModel(WMConfig(channels=[32, 32, 32, 32]))
    # DIAMOND zero-inits conv_out and every ResBlock.conv2, so conditioning has no effect at init.
    for mod in m.modules():
        if isinstance(mod, torch.nn.Conv2d):
            torch.nn.init.normal_(mod.weight, std=0.05)
    obs = torch.randn(1, 12, 32, 32)
    xt = torch.randn(1, 3, 32, 32)
    t = torch.tensor([0.5])
    v1, _ = m(xt, t, obs, torch.zeros(1, 4, 2))
    v2, _ = m(xt, t, obs, torch.ones(1, 4, 2))
    assert (v1 - v2).abs().max() > 0


def test_loss_and_sampler():
    torch.manual_seed(0)
    m = FlowWorldModel(WMConfig(channels=[32, 32, 32, 32]))
    obs = torch.randn(2, 12, 96, 96)
    act = torch.randn(2, 4, 2)
    nxt = torch.rand(2, 3, 96, 96) * 2 - 1
    loss, logs = flow_matching_loss(m, obs, act, nxt, torch.randn(2, 2))
    loss.backward()
    assert torch.isfinite(loss)
    x, s = sample_next(m, obs, act, steps=2)
    assert x.shape == nxt.shape and x.abs().max() <= 1


def test_overfit_single_pair():
    torch.manual_seed(0)
    m = FlowWorldModel(WMConfig(channels=[32, 32, 32, 32], state_head=False))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    obs = torch.randn(1, 12, 32, 32)
    act = torch.randn(1, 4, 2)
    nxt = torch.rand(1, 3, 32, 32) * 2 - 1
    first = None
    for _ in range(150):
        loss, _ = flow_matching_loss(m, obs.expand(8, -1, -1, -1), act.expand(8, -1, -1), nxt.expand(8, -1, -1, -1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.6 * first


def test_sample_seq_alignment():
    import numpy as np
    import pytest

    from pwg.wm.sampler import WindowSampler, norm_xy

    root = Path(__file__).resolve().parents[1] / "data" / "pusht_pert_v1"
    if not (root / "steps.npz").exists():
        pytest.skip("dataset not built")
    ws = WindowSampler(root, "val", 4)
    b = ws.sample_seq(8, np.random.default_rng(0), 5)
    assert b["targets"].shape[:2] == (8, 5) and b["fut_act"].shape == (8, 4, 2)
    assert (b["targets"][:, 0] == b["next"]).all()
    assert np.allclose(b["target_states"][:, 0], b["next_state"])
    s, t = ws.start[:1], np.array([0])
    g = ws._gather(s, t)
    rows = s[0] + np.arange(1, 6)
    assert (ws.frames[rows[0]] == g["next"][0]).all()
    assert np.allclose(norm_xy(ws.action[rows[:-1]]), norm_xy(ws.action[s[0] + 1 : s[0] + 5]))
