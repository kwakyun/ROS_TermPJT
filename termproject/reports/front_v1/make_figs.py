"""[W4] 비교 그림: yaw 구간별 성공률 + 학습 곡선.
  python reports/front_v1/make_figs.py RUN:TAG [RUN:TAG ...]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "front_v1"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = sys.argv[1:]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    bins = ["0-15", "15-30", "30-40", "40-45"]
    w = 0.8 / len(items)
    for i, it in enumerate(items):
        run, tag = it.split(":")
        d = json.loads((OUT / f"{run}_{tag}_yaw.json").read_text(encoding="utf-8"))
        rates = [100 * d["bins"][b]["rate"] for b in bins]
        ax[0].bar(np.arange(4) + i * w, rates, w, label=f"{run} {tag} ({d['success']}/{d['n']})")
    ax[0].set_xticks(np.arange(4) + 0.4 - w / 2, [f"|yaw| {b}°" for b in bins])
    ax[0].set_ylim(60, 101); ax[0].set_ylabel("success [%]"); ax[0].legend(fontsize=7, loc="lower left")
    ax[0].axhline(90, c="k", lw=0.7, ls="--")
    seen = set()
    for it in items:
        run = it.split(":")[0]
        if run in seen:
            continue
        seen.add(run)
        p = ROOT / "runs" / run / "eval_history.csv"
        rows = list(csv.DictReader(p.open()))
        ax[1].plot([int(r["timesteps"]) for r in rows], [100 * float(r["success_rate"]) for r in rows], "o-", ms=3, label=run)
    ax[1].set_xlabel("timesteps"); ax[1].set_ylabel("quick eval success (30 ep) [%]"); ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "compare_yaw_and_curves.png", dpi=100)
    print("saved", OUT / "compare_yaw_and_curves.png")


if __name__ == "__main__":
    main()
