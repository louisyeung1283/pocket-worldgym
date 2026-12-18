"""Generate the fixed evaluation seed list and the disjoint training-seed range (leakage control)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EVAL = list(range(100000, 100500))
cfg = {
    "eval_seeds": EVAL,
    "pilot_seeds": EVAL[:50],
    "train_seed_range": [0, 99999],
    "reader_seed_range": [200000, 209999],
    "sanity_seed_range": [300000, 300999],
    "notes": "Env initial state is a deterministic function of the reset seed (docs/environment.md).",
}
(ROOT / "configs" / "eval_seeds.yaml").write_text(yaml.safe_dump(cfg, default_flow_style=None, width=200))
print("wrote configs/eval_seeds.yaml")
