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
            c.plot_by_family(ax, d[tag]["protocols"][p], disp, c.COLORS[p], label=p, linestyle="--" if p == "P3" else "-")
        ax.set_title(title)
        ax.set_xlabel(fs.axis_label("Mean displacement", "px"))
        ax.set_xlim(-0.3, 16.5)
    axes[0].set_ylabel(fs.axis_label("Change-class F1", "%"))
    # one shared legend row below the panels (covers no data): conventions by colour, perturbation families by marker shape
    from matplotlib.lines import Line2D
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([0], [0], color="#555555", marker="o", markersize=3.2)]
    handles += [Line2D([0], [0], color="#555555", marker=c.FAMILY_MARKERS[f], markersize=4, markerfacecolor="white", linestyle="none")
                for f in ("R", "S", "L")]
    labels += [c.FAMILY_NAMES[f] for f in ("T", "R", "S", "L")]
    fig.legend(handles, labels, loc="outside lower center", ncol=7, fontsize=fs.MIN_FONT_PT, columnspacing=1.2, handlelength=2.2)
    fs.panel_labels(axes)
    print(c.save(fig, "fig03_conventions"))


if __name__ == "__main__":
    main()
