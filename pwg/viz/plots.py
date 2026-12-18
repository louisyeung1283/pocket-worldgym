"""Headline plot: ranking accuracy vs real rollouts per policy, for real-only, hybrid, WM-only and baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [
    ("real_only", "Real rollouts only", "#257de0", "-"),
    ("cv_shared_xf", "Hybrid (real + world model)", "#f47230", "-"),
    ("wm", "World model only (0 real)", "#00b894", "--"),
    ("race_cumdev", "RACE-inspired score (0 real)", "#f2a600", ":"),
    ("action_mse (neg)", "Action MSE (0 real)", "#ee7fac", ":"),
]
METRICS = [("spearman", "Spearman vs 500-episode truth"), ("pacc", "Pairwise accuracy (significantly different pairs)")]


def headline(curves: Path, out: Path, outcome="max_coverage", horizon=300):
    d = pd.read_csv(curves)
    d = d[(d.outcome == outcome) & (d.horizon == horizon)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, (met, title) in zip(axes, METRICS):
        m = d[d.metric == met]
        for key, label, col, ls in SERIES:
            s = m[m.series == key].sort_values("k")
            if s.empty:
                continue
            if s.horizontal.iloc[0] in (True, "True"):
                v = s.value.iloc[0]
                ax.axhline(v, color=col, lw=2, ls=ls, zorder=2)
            else:
                ax.plot(s.k, s.value, color=col, lw=2, ls=ls, marker="o", ms=4, zorder=3, label=label)
                if s.lo.notna().any():
                    ax.fill_between(s.k, s.lo, s.hi, color=col, alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Real rollouts per policy (k)", color=INK2, fontsize=9)
        ax.grid(True, color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    handles = [plt.Line2D([], [], color=c, lw=2, ls=ls) for _, _, c, ls in SERIES]
    fig.legend(handles, [label for _, label, _, _ in SERIES], loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle(
        f"Ranking 12 PushT policies ({outcome.replace('_', ' ')}, {horizon} steps); bands = 95% CI",
        fontsize=11,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default="results/analysis/wm_v2_baselines/curves.csv")
    ap.add_argument("--out", default="results/plots/headline.png")
    ap.add_argument("--horizon", type=int, default=300)
    a = ap.parse_args()
    print(headline(Path(a.curves), Path(a.out), horizon=a.horizon))
