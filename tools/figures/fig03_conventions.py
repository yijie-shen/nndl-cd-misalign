#!/usr/bin/env python3
"""Fig. 3 (double column): F1 under the three evaluation conventions over 14 perturbation conditions, three models.
Only the translation family (clean, T1-T16) is connected and shaded (95 % bootstrap interval); R, S and L conditions are separate markers with vertical interval bars.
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
            c.plot_by_family(ax, d[tag]["protocols"][p], disp, c.COLORS[p], label=p)
        ax.set_title(title)
        ax.set_xlabel(fs.axis_label("Mean displacement", "px"))
        ax.set_xlim(-0.3, 16.5)
    axes[0].set_ylabel(fs.axis_label("Change-class F1", "%"))
    first = axes[0].legend(loc="lower left", title="Convention", title_fontsize=fs.MIN_FONT_PT)
    axes[0].add_artist(first)
    c.family_legend(axes[1], loc="lower left", title="Perturbation family", title_fontsize=fs.MIN_FONT_PT)
    fs.panel_labels(axes)
    print(c.save(fig, "fig03_conventions"))


if __name__ == "__main__":
    main()
