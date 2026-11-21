#!/usr/bin/env python3
"""Fig. 3 (double column): F1 under the three evaluation conventions over 14 perturbation conditions, three models.
Data: analysis/formal/d1/analysis_d.json -> models.<tag>.protocols.<P>.<condition>.{f1, f1_ci95}; x = analysis/formal/displacement.json."""
import numpy as np

import common as c
from common import fs

MODELS = [("bit_seed0", "BIT seed 0"), ("bit_seed1", "BIT seed 1"), ("base_seed0", "Base CNN seed 0")]


def main():
    fs.apply()
    d = c.load(c.ANALYSIS / "formal" / "d1" / "analysis_d.json")["models"]
    disp = c.displacement()
    order = sorted(c.CONDITIONS, key=lambda k: disp[k])
    x = np.array([disp[k] for k in order])
    fig, axes = fs.figure("double", cols=3, height=2.45, sharey=True)
    for ax, (tag, title) in zip(axes, MODELS):
        for p in ("P1", "P2", "P3"):
            rows = d[tag]["protocols"][p]
            y = np.array([rows[k]["f1"] for k in order])
            lo = np.array([rows[k]["f1_ci95"][0] for k in order])
            hi = np.array([rows[k]["f1_ci95"][1] for k in order])
            ax.fill_between(x, lo, hi, color=c.COLORS[p], alpha=0.2, linewidth=0)
            ax.plot(x, y, color=c.COLORS[p], marker="o", markersize=2.5, label=p)
        ax.set_title(title)
        ax.set_xlabel(fs.axis_label("Mean displacement", "px"))
        ax.set_xlim(-0.3, 16.5)
    axes[0].set_ylabel(fs.axis_label("Change-class F1", "%"))
    axes[0].legend(loc="lower left")
    fs.panel_labels(axes)
    print(c.save(fig, "fig03_conventions"))


if __name__ == "__main__":
    main()
