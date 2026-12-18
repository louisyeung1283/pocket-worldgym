import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pwg.reader.coverage import GOAL, coverage_from_pose  # noqa: E402
from pwg.reader.data import gen_chunk, sample_block_near_goal  # noqa: E402
from pwg.reader.model import PoseReader, ReaderConfig, augment, decode, encode_states, pose_metrics, predict_states  # noqa: E402


def _states(n=300, seed=0):
    rng = np.random.default_rng(seed)
    s = np.c_[rng.uniform(0, 512, (n, 2)), rng.uniform(100, 400, (n, 2)), rng.uniform(-10, 10, n)]
    near = np.c_[rng.uniform(0, 512, (n, 2)), np.zeros((n, 3))]
    for i in range(n):
        xy, th = sample_block_near_goal(rng)
        near[i, 2:4], near[i, 4] = xy, th
    exact = np.r_[0, 0, GOAL[0], GOAL[1], GOAL[2]][None]
    return np.concatenate([s, near, exact])


def test_label_roundtrip_coverage_exact():
    s = _states()
    cov_t = coverage_from_pose(s[:, 2:4], s[:, 4])
    assert (cov_t > 0.95).sum() > 20 and cov_t[-1] == 1.0
    r = decode(encode_states(s, np.float64))
    np.testing.assert_allclose(r[:, :4], s[:, :4], atol=1e-9)
    np.testing.assert_allclose(coverage_from_pose(r[:, 2:4], r[:, 4]), cov_t, atol=1e-12)
    r32 = decode(encode_states(s))
    assert np.abs(coverage_from_pose(r32[:, 2:4], r32[:, 4]) - cov_t).max() < 1e-5


def test_model_shapes():
    for cfg in (ReaderConfig(), ReaderConfig(widths=[16, 32, 64, 96], stem_stride=2), ReaderConfig(in_frames=4)):
        m = PoseReader(cfg)
        x = torch.rand(3, 3 * cfg.in_frames, 96, 96)
        assert m(x).shape == (3, 6)
    assert sum(p.numel() for p in PoseReader(ReaderConfig()).parameters()) < 2.5e6


def test_augment_range_and_predict():
    x = torch.rand(4, 3, 96, 96)
    y = augment(x, 1.0, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    frames = np.random.default_rng(0).integers(0, 256, (5, 96, 96, 3), dtype=np.uint8)
    assert predict_states(PoseReader(ReaderConfig(widths=[16, 16, 16, 16], blocks=1)), frames).shape == (5, 5)


def test_gen_chunk_deterministic_and_metrics():
    f1, s1, m1 = gen_chunk(200003, 4)
    f2, s2, _ = gen_chunk(200003, 4)
    assert f1.shape == (4, 96, 96, 3) and f1.dtype == np.uint8 and s1.shape == (4, 5)
    assert (f1 == f2).all() and (s1 == s2).all()
    r = pose_metrics(s1, s1)
    assert r["all"]["coverage_abs_mean"] == 0 and r["all"]["success_flip_rate"] == 0
