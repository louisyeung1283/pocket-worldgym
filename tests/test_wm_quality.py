import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pwg.eval import wm_quality as Q  # noqa: E402
from pwg.reader.coverage import GOAL, coverage_from_pose  # noqa: E402
from pwg.wm.model import FlowWorldModel, WMConfig  # noqa: E402
from pwg.wm.sampler import imagine  # noqa: E402

SMOKE_CKPT = ROOT / "checkpoints/arch_c64_p2/ema_final.pt"
CPU_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}


def test_psnr_ssim_synthetic():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)
    assert np.all(Q.psnr(a, a) > 100)
    assert np.allclose(Q.ssim(a, a), 1.0)
    b = np.clip(a.astype(int) + 16, 0, 255).astype(np.uint8)
    mse = ((a.astype(float) - b) ** 2).reshape(3, -1).mean(1)
    assert np.allclose(Q.psnr(a, b), 10 * np.log10(255**2 / mse), atol=1e-4)
    assert np.all(Q.ssim(a, b) < 1.0)


def test_pose_errors_and_wrap():
    t = np.array([[100, 100, 256, 256, GOAL[2]]], float)
    p = t + [[3, 4, 6, 8, np.deg2rad(370)]]
    e = Q.pose_errors(p, t)
    assert np.isclose(e["agent_px"][0], 5) and np.isclose(e["block_px"][0], 10)
    assert np.isclose(e["angle_deg"][0], 10)
    assert np.isclose(e["cov_true"][0], 1.0)
    assert np.isclose(e["cov_abs"][0], abs(coverage_from_pose(p[0, 2:4], p[0, 4]) - 1.0))


def test_running_max_err_ignores_invalid():
    cp = np.array([[0.1, 0.5, 0.2, 0.9]])
    ct = np.array([[0.2, 0.3, 0.6, 0.0]])
    valid = np.array([[True, True, True, False]])
    r = Q.running_max_err(cp, ct, valid)
    assert np.allclose(r[0, :3], [0.1, 0.2, 0.1]) and np.isnan(r[0, 3])


def test_mean_sd_cosine_pairwise():
    d = Q.mean_sd([1.0, 3.0, np.nan])
    assert d["mean"] == 2.0 and np.isclose(d["sd"], np.sqrt(2)) and d["n"] == 2
    assert np.allclose(Q.cosine([[1, 0], [0, 2]], [[2, 0], [0, -1]]), [1, -1])
    D = Q.pairwise_dist(np.array([[0, 0], [3, 4]], float))
    assert np.allclose(D, [[0, 5], [5, 0]])


def test_scripted_actions():
    a0, c = np.array([200.0, 200.0]), np.array([250.0, 200.0])
    L = Q.scripted_actions("left", a0, c, 5, 10)
    assert np.allclose(L[-1], [150, 200])
    assert np.allclose(Q.scripted_actions("stay", a0, c, 3), a0)
    tb = Q.scripted_actions("toward_block", a0, c, 2, 10)
    assert np.allclose(tb[0], [210, 200])
    rot = Q.scripted_actions("rotate", a0, c, 10, 10)
    assert np.allclose(np.linalg.norm(rot - c, axis=1), 50, atol=1e-3)
    assert Q.scripted_actions("right", np.array([505.0, 0]), c, 3).max() <= 512


def test_agent_block_distance():
    d = Q.agent_block_distance(np.array([[256.0, 256.0], [256.0, 100.0]]), np.array([[256, 256, 0.0]] * 2))
    assert d[0] == 0 and np.isclose(d[1], 156)


def test_one_step_rollout_shape():
    torch.manual_seed(0)
    m = FlowWorldModel(WMConfig(channels=[16, 16, 16, 16], cond_channels=32, patch=2)).eval()
    ctx = np.zeros((2, 4, 96, 96, 3), np.uint8)
    f, xy = imagine(m, ctx, np.full((2, 3, 2), 256, np.float32), np.full((2, 1, 2), 300, np.float32), euler_steps=1)
    assert f.shape == (2, 1, 96, 96, 3) and f.dtype == np.uint8 and xy.shape == (2, 1, 2)


@pytest.mark.skipif(not SMOKE_CKPT.exists(), reason="smoke checkpoint missing")
def test_control_script_runs_3_steps():
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/eval_wm_control.py"),
            "--ckpt",
            str(SMOKE_CKPT),
            "--datasets",
            "data/pusht_pert_v1",
            "--n-starts",
            "1",
            "--steps",
            "3",
            "--seeds",
            "1",
            "--kinds",
            "stay,left,toward_block",
            "--n-gifs",
            "0",
            "--tag",
            "pytest",
            "--threads",
            "2",
        ],
        capture_output=True,
        text=True,
        env=CPU_ENV,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert (Q.out_dir(SMOKE_CKPT) / "control_pytest.json").exists()


@pytest.mark.skipif(not SMOKE_CKPT.exists(), reason="smoke checkpoint missing")
def test_fidelity_script_tiny():
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/eval_wm_fidelity.py"),
            "--ckpt",
            str(SMOKE_CKPT),
            "--datasets",
            "data/pusht_pert_v1",
            "--n-eps",
            "1",
            "--horizon",
            "2",
            "--seeds",
            "1",
            "--n-gifs",
            "0",
            "--tag",
            "pytest",
            "--threads",
            "2",
        ],
        capture_output=True,
        text=True,
        env=CPU_ENV,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]


@pytest.mark.skipif(not SMOKE_CKPT.exists(), reason="smoke checkpoint missing")
def test_play_headless():
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "play.py"),
            "--ckpt",
            str(SMOKE_CKPT),
            "--headless",
            "--steps",
            "4",
            "--hz",
            "0",
            "--threads",
            "2",
        ],
        capture_output=True,
        text=True,
        env=CPU_ENV,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert '"loop_fps"' in r.stdout
