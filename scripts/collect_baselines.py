"""Collect per-policy rollout-free baseline scores into one file for analyze_evaluators.py --extra."""

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="configs/policy_train/policy_set_v1.yaml")
    ap.add_argument("--tag", default="heldout31")
    ap.add_argument("--out", default="results/baselines/extra_scores_set_v1.json")
    a = ap.parse_args()
    names = [Path(p).stem for p in yaml.safe_load((ROOT / a.set).read_text())["policies"]]
    scores = {"action_mse (neg)": [], "race_cumdev": []}
    for n in names:
        s = json.loads((ROOT / "results/baselines" / f"{n}_{a.tag}.json").read_text())["summary"]
        scores["action_mse (neg)"].append(-s["action_mse_px_common_h"])
        scores["race_cumdev"].append(s["cumdev_score_common_h"])
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
