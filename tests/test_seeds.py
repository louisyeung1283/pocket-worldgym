from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _range(r):
    return set(range(r[0], r[1] + 1))


def test_seed_sets_disjoint():
    c = yaml.safe_load((ROOT / "configs" / "eval_seeds.yaml").read_text())
    ev = set(c["eval_seeds"])
    assert len(ev) == 500
    for k in ("train_seed_range", "reader_seed_range", "sanity_seed_range"):
        assert ev.isdisjoint(_range(c[k])), k
    assert _range(c["train_seed_range"]).isdisjoint(_range(c["reader_seed_range"]))


def test_generated_data_avoids_eval_seeds():
    import numpy as np

    c = yaml.safe_load((ROOT / "configs" / "eval_seeds.yaml").read_text())
    ev = set(c["eval_seeds"])
    for f in (ROOT / "data").glob("**/seeds*.npy"):
        s = set(np.load(f).tolist())
        assert ev.isdisjoint(s), f
