import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pwg.data.dataset import PushTPertDataset, make_splits, open_frames  # noqa: E402
from pwg.data.generate import build_specs, generate  # noqa: E402

DATA = ROOT / "data" / "pusht_pert_v1"


def _small_cfg():
    cfg = yaml.safe_load((ROOT / "configs" / "data_v1.yaml").read_text())
    cfg["sources"]["scripted"]["n_episodes"] = 3
    cfg["sources"]["scripted"]["length"] = [20, 30]
    cfg["sources"]["gauss"]["sigmas"] = [10]
    return cfg


def _fake_demos(n=4, seed=0):
    rng = np.random.default_rng(seed)
    lens = rng.integers(15, 25, size=n)
    actions = [np.clip(256 + np.cumsum(rng.normal(0, 15, (L, 2)), 0), 0, 512) for L in lens]
    pose = np.stack([rng.uniform(150, 350, n), rng.uniform(150, 350, n), rng.uniform(-3, 3, n)], 1)
    state0 = np.stack([rng.uniform(40, 80, n), rng.uniform(40, 80, n)], 1)
    return lens, actions, pose, state0


def _hash_dir(d: Path) -> dict:
    out = {}
    for f in sorted(d.iterdir()):
        if f.suffix in (".u8", ".npy"):
            out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        elif f.suffix == ".npz":
            z = np.load(f)
            out[f.name] = {k: hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest() for k in z.files}
    return out


@pytest.fixture(scope="module")
def small():
    tmp = tempfile.TemporaryDirectory()
    cfg = _small_cfg()
    lens, actions, pose, state0 = _fake_demos()
    specs = build_specs(cfg, lens, pose, state0)
    a, b = Path(tmp.name) / "a", Path(tmp.name) / "b"
    generate(cfg, specs, actions, a, workers=1, log=None)
    generate(cfg, build_specs(cfg, lens, pose, state0), actions, b, workers=2, log=None)
    (a / "splits.json").write_text(json.dumps(make_splits(a, dict(seed=0, test_frac=0.25, val_frac=0.25))))
    yield cfg, specs, actions, a, b
    tmp.cleanup()


def test_generation_bit_reproducible(small):
    _, _, _, a, b = small
    ha, hb = _hash_dir(a), _hash_dir(b)
    assert ha == hb and "frames.u8" in ha


def test_layout_and_actions(small):
    cfg, specs, _, a, _ = small
    ep = np.load(a / "episodes.npz")
    st = np.load(a / "steps.npz")
    fr = open_frames(a)
    assert fr.shape[0] == int((ep["length"] + 1).sum()) == len(st["action"])
    last = ep["obs_from"] + ep["length"]
    assert np.isnan(st["action"][last]).all()
    mask = np.ones(len(st["action"]), bool)
    mask[last] = False
    acts = st["action"][mask]
    assert np.isfinite(acts).all() and acts.min() >= 0 and acts.max() <= 512
    assert set(ep["source_names"][ep["source"]]) == {"exact", "gauss", "offset", "randseg", "scripted"}


def test_frames_match_pixel_obs(small):
    from pwg.data.env_utils import make_env, set_state

    cfg, specs, _, a, _ = small
    ep = np.load(a / "episodes.npz")
    st = np.load(a / "steps.npz")
    fr = open_frames(a)
    env = make_env("pixels_agent_pos")
    for i in [0, len(specs) - 1]:
        s, T = int(ep["obs_from"][i]), int(ep["length"][i])
        if specs[i]["source"] == "scripted":
            obs, _ = env.reset(seed=specs[i]["reset_seed"])
        else:
            obs, _ = set_state(env, specs[i]["init"])
        for t in range(T):
            assert np.array_equal(obs["pixels"], fr[s + t])
            assert np.allclose(obs["agent_pos"], st["agent_pos"][s + t], atol=1e-3)
            obs, *_ = env.unwrapped.step(st["action"][s + t])
        assert np.array_equal(obs["pixels"], fr[s + T])


def test_loader_shapes_and_padding(small):
    _, _, _, a, _ = small
    ds = PushTPertDataset(a, split=None, n_context=4)
    st = np.load(a / "steps.npz")
    fr = open_frames(a)
    s0 = ds[0]
    assert s0["context_frames"].shape == (4, 3, 96, 96) and s0["context_frames"].dtype.is_floating_point is False
    assert s0["context_actions"].shape == (4, 2) and s0["next_frame"].shape == (3, 96, 96)
    assert s0["next_agent_pos"].shape == (2,)
    assert s0["pad_mask"].tolist() == [True, True, True, False]
    assert np.allclose(s0["context_actions"][:3].numpy(), st["agent_pos"][0])
    assert (s0["context_frames"][0] == s0["context_frames"][3]).all()
    e, t = ds.locate(len(ds) - 1)
    last = ds[len(ds) - 1]
    end_row = int(ds.ep["obs_from"][e] + ds.ep["length"][e])
    assert t == ds.ep["length"][e] - 1
    assert np.array_equal(last["next_frame"].permute(1, 2, 0).numpy(), fr[end_row])
    assert np.isfinite(last["context_actions"].numpy()).all()
    assert len(ds) == int(ds.ep["length"].sum())
    first = PushTPertDataset(a, split=None, action_pad="first")[0]
    assert np.allclose(first["context_actions"][:3].numpy(), st["action"][0])


def _check_split_disjoint(root: Path):
    sp = json.loads((root / "splits.json").read_text())
    ep = np.load(root / "episodes.npz")
    seen_demo, seen_seed, seen_ep = {}, {}, set()
    for k in ("train", "val", "test"):
        idx = np.array(sp["episodes"][k], dtype=int)
        assert seen_ep.isdisjoint(idx.tolist())
        seen_ep |= set(idx.tolist())
        for d in set(ep["demo_id"][idx][ep["demo_id"][idx] >= 0].tolist()):
            assert seen_demo.setdefault(d, k) == k
        for s in set(ep["reset_seed"][idx][ep["reset_seed"][idx] >= 0].tolist()):
            assert seen_seed.setdefault(s, k) == k
    assert len(seen_ep) == len(ep["length"])
    for k in ("train", "val", "test"):
        assert set(sp["demo_ids"][k]) == {d for d, v in seen_demo.items() if v == k}


def test_split_disjoint_small(small):
    _check_split_disjoint(small[3])


@pytest.mark.skipif(not (DATA / "splits.json").exists(), reason="full dataset not generated")
def test_split_disjoint_full():
    _check_split_disjoint(DATA)
    sp = json.loads((DATA / "splits.json").read_text())
    n = sum(len(v) for v in sp["demo_ids"].values())
    assert n == 206 and len(sp["demo_ids"]["test"]) == round(0.10 * n) and len(sp["demo_ids"]["val"]) == round(0.05 * n)


@pytest.mark.skipif(not (DATA / "episodes.npz").exists(), reason="full dataset not generated")
def test_full_seeds_in_train_range():
    c = yaml.safe_load((ROOT / "configs" / "eval_seeds.yaml").read_text())
    lo, hi = c["train_seed_range"]
    seeds = np.load(DATA / "seeds.npy")
    ep = np.load(DATA / "episodes.npz")
    used = ep["reset_seed"][ep["reset_seed"] >= 0]
    assert set(used.tolist()) == set(seeds.tolist())
    assert seeds.min() >= lo and seeds.max() <= hi
    assert set(seeds.tolist()).isdisjoint(c["eval_seeds"])
    assert (ep["reset_seed"][ep["source_names"][ep["source"]] != "scripted"] == -1).all()


@pytest.mark.skipif(not (DATA / "splits.json").exists(), reason="full dataset not generated")
def test_full_loader_sample():
    ds = PushTPertDataset(DATA, split="val")
    s = ds[len(ds) // 2]
    assert s["context_frames"].shape == (4, 3, 96, 96) and s["next_frame"].shape == (3, 96, 96)


DATA_V2 = ROOT / "data" / "pusht_pert_v2_policy"


def test_v2_seed_pool_excludes_v1_and_eval():
    from pwg.data.policy_rollouts import build_batches

    cfg = yaml.safe_load((ROOT / "configs" / "data_v2_policy.yaml").read_text())
    ev = set(yaml.safe_load((ROOT / "configs" / "eval_seeds.yaml").read_text())["eval_seeds"])
    v1 = set(range(0, 100000, 3))
    seeds = [s["reset_seed"] for b in build_batches(cfg, v1) for s in b]
    assert len(set(seeds)) == len(seeds) == cfg["n_episodes"]
    assert v1.isdisjoint(seeds) and ev.isdisjoint(seeds) and min(seeds) >= 0 and max(seeds) <= 99999


@pytest.mark.skipif(
    not (DATA_V2 / "splits.json").exists() or not (DATA / "seeds.npy").exists(), reason="v1/v2 datasets not generated"
)
def test_v2_data_seeds_and_schema():
    c = yaml.safe_load((ROOT / "configs" / "eval_seeds.yaml").read_text())
    lo, hi = c["train_seed_range"]
    v2 = set(np.load(DATA_V2 / "seeds.npy").tolist())
    v1 = set(np.load(DATA / "seeds.npy").tolist())
    ep = np.load(DATA_V2 / "episodes.npz")
    assert v2 == set(ep["reset_seed"].tolist()) and len(v2) == len(ep["reset_seed"])
    assert v2.isdisjoint(v1) and v2.isdisjoint(c["eval_seeds"]) and min(v2) >= lo and max(v2) <= hi
    assert (ep["policy"] == "vqbet_pusht").all()
    _check_split_disjoint(DATA_V2)
    st = np.load(DATA_V2 / "steps.npz")
    fr = open_frames(DATA_V2)
    assert fr.shape[0] == len(st["action"]) == len(st["coverage"]) == int((ep["length"] + 1).sum())
    assert np.isnan(st["action"][ep["obs_from"] + ep["length"]]).all()
    s = PushTPertDataset(DATA_V2, split="test")[0]
    assert s["context_frames"].shape == (4, 3, 96, 96)


def test_v2_policy_batch_deterministic():
    import torch

    from pwg.data.env_utils import make_env
    from pwg.data.policy_rollouts import build_batches, run_batch
    from pwg.policies.wrapper import load_policy

    cfg = yaml.safe_load((ROOT / "configs" / "data_v2_policy.yaml").read_text())
    cfg.update(n_episodes=2, batch_size=2, max_len=12)
    torch.set_num_threads(1)
    pol = load_policy(cfg["policy_config"], device="cpu")
    envs = [make_env("state") for _ in range(2)]
    batch = build_batches(cfg, set())[0]
    r1 = run_batch(batch, cfg, pol, envs)
    r2 = run_batch(batch, cfg, pol, envs)
    for a, b in zip(r1, r2):
        assert len(a["action"]) == 12 and a["frames"].shape == (13, 96, 96, 3)
        for k in ("frames", "action", "block", "coverage"):
            assert np.array_equal(a[k], b[k]), k
