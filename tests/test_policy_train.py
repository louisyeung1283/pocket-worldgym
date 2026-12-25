import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_policy as tp  # noqa: E402

CFG = ROOT / "configs" / "policy_train" / "diff_s_s1.yaml"
SPLITS_PATH = ROOT / "data" / "pusht_pert_v1" / "splits.json"


def _splits():
    return json.loads(SPLITS_PATH.read_text())["demo_ids"]


@pytest.fixture(scope="module")
def built():
    if not SPLITS_PATH.exists():
        pytest.skip("data/pusht_pert_v1/splits.json not generated")
    C = tp.load_cfg(CFG)
    pcfg = tp.make_policy_cfg(C, "cpu")
    ds = tp.build_dataset(C, pcfg, frame_cache=False)
    return C, pcfg, ds


def test_train_split_excludes_heldout(built):
    _, _, ds = built
    splits = _splits()
    eps = set(int(e) for e in ds.hf_dataset["episode_index"])
    assert eps == set(splits["train"]) and sorted(ds.episodes) == sorted(splits["train"])
    assert not eps & (set(splits["val"]) | set(splits["test"]))
    lengths = np.asarray(ds.meta.episodes["length"])
    assert len(ds) == int(lengths[splits["train"]].sum())


def test_stats_use_train_frames_only(built):
    _, pcfg, ds = built
    st = tp.train_stats(ds, pcfg)
    assert int(st["action"]["count"][0]) == len(ds) < ds.meta.total_frames
    acts = np.stack(ds.hf_dataset.with_format("numpy")["action"])
    np.testing.assert_allclose(st["action"]["max"], acts.max(0))


def test_stats_code_reproduces_lerobot_full_stats():
    import lerobot.policies  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    pcfg = PreTrainedConfig.from_pretrained("lerobot/diffusion_pusht")
    ds = LeRobotDataset("lerobot/pusht", video_backend="pyav")
    st = tp.train_stats(ds, pcfg)
    for key in ("observation.state", "action"):
        ref = ds.meta.stats[key]
        np.testing.assert_allclose(st[key]["min"], ref["min"])
        np.testing.assert_allclose(st[key]["max"], ref["max"])
        np.testing.assert_allclose(st[key]["mean"], ref["mean"], rtol=1e-4)
        np.testing.assert_allclose(st[key]["std"], ref["std"], rtol=1e-3)


def test_frame_cache_matches_pyav_decode(built):
    C, pcfg, _ = built
    plain = tp.build_dataset(C, pcfg, frame_cache=False)
    cached = tp.build_dataset(C, pcfg, frame_cache=True)
    idx = [0, 1, 500, len(plain) - 1] + list(np.random.default_rng(0).choice(len(plain), 8, replace=False))
    for a, b in zip(plain.__getitems__(idx), cached.__getitems__(idx)):
        assert a["observation.image"].dtype == torch.uint8 and a["observation.image"].shape == (2, 3, 96, 96)
        assert torch.equal(a["observation.image"], b["observation.image"])
        assert torch.equal(a["observation.image_is_pad"], b["observation.image_is_pad"])


@pytest.mark.skipif(not SPLITS_PATH.exists(), reason="data/pusht_pert_v1/splits.json not generated")
def test_two_steps_export_and_load(tmp_path):
    splits = _splits()
    C = yaml.safe_load(CFG.read_text())
    C["name"] = "t_smoke"
    C["train"].update(steps=2, export_steps=[2], ckpt_every=2, log_every=1)
    cfg = tmp_path / "t_smoke.yaml"
    cfg.write_text(yaml.safe_dump(C))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train_policy.py"),
            "--config",
            str(cfg),
            "--device",
            "cpu",
            "--out-root",
            str(tmp_path / "ck"),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    out = tmp_path / "ck" / "t_smoke"
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert [x["step"] for x in log] == [1, 2] and all(np.isfinite(x["loss"]) for x in log)
    assert json.loads((out / "train_episodes.json").read_text()) == sorted(splits["train"])
    assert (out / "resume.pt").exists()

    from pwg.policies import load_policy

    pol = load_policy(
        {
            "name": "t",
            "repo_id": str(out / "step_0000002"),
            "overrides": {"noise_scheduler_type": "DDIM", "num_inference_steps": 10},
        },
        device="cpu",
    )
    assert pol.describe()["scheduler"] == "DDIMScheduler"
    assert tuple(pol.policy.config.down_dims) == (128, 256, 512)
    rng = np.random.default_rng(0)
    pol.reset(episode_seeds=[1, 2])
    a = pol.act(
        {"pixels": rng.integers(0, 256, (2, 96, 96, 3), dtype=np.uint8), "agent_pos": rng.uniform(50, 450, (2, 2))}
    )
    assert a.shape == (2, 2) and np.isfinite(a).all()
