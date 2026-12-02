#!/usr/bin/env python3
"""Fig. 5 (single column): (a) P2 robustness of BIT seed 0 / seed 1 (baselines) and the two augmented models (points only); (b) recovery rho(c) with paired 95 % intervals.
Data: analysis/formal/d3/analysis_d.json -> models.<tag>.protocols.P2.<c>.{f1,f1_ci95}; D3.<tag>.R_by_condition.<c>.R.{point,ci95};
x = analysis/formal/displacement.json."""
import numpy as np

import common as c
from common import fs


def main():
    fs.apply()
    d3 = c.load(c.ANALYSIS / "formal" / "d3" / "analysis_d.json")
    disp = c.displacement()
    order = sorted(c.CONDITIONS, key=lambda k: disp[k])
    x = np.array([disp[k] for k in order])
    fig, axes = fs.figure("single", rows=2, height=4.2)
    ax = axes[0]
    style = {"bit_seed0": ("BIT seed 0", c.COLORS["black"], "-"), "bit_seed1": ("BIT seed 1", c.COLORS["gray"], "--"),
             "bit_aug8_seed0": ("AUG8", c.COLORS["aug8"], "-"), "bit_aug16_seed0": ("AUG16", c.COLORS["aug16"], "-")}
    for tag, (label, color, ls) in style.items():
        c.plot_by_family(ax, d3["models"][tag]["protocols"]["P2"], disp, color, label=label, linestyle=ls, show_ci=False, markersize=2.6)
    ax.set_xlabel(fs.axis_label("Mean displacement", "px"))
    ax.set_ylabel(fs.axis_label("P2 change-class F1", "%"))
    ax.set_xlim(-0.3, 16.5)
    ax.set_xticks(range(0, 17, 2))
    ax.set_ylim(83, 89)   # truncated y axis (F1 83-89 %), stated in figures/README.md
    first = ax.legend(loc="lower left", ncol=2)
    ax.add_artist(first)
    # marker-shape legend for panel (a), placed directly under panel (a)'s x axis label
    from matplotlib.lines import Line2D
    fam = [Line2D([0], [0], color="#555555", marker="o", markersize=3, label="translation (T, connected)")]
    fam += [Line2D([0], [0], color="#555555", marker=c.FAMILY_MARKERS[f], markersize=4, markerfacecolor="white", linestyle="none",
                   label=c.FAMILY_NAMES[f]) for f in ("R", "S", "L")]
    ax.legend(handles=fam, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=fs.MIN_FONT_PT, borderaxespad=0)
    ax = axes[1]
    conditions = ["T16", "R2", "S1.02"]
    width = 0.35
    for i, (tag, label) in enumerate((("bit_aug8_seed0", "AUG8"), ("bit_aug16_seed0", "AUG16"))):
        r = [d3["D3"][tag]["R_by_condition"][k]["R"] for k in conditions]
        pts = np.array([v["point"] for v in r])
        err = np.array([[v["point"] - v["ci95"][0] for v in r], [v["ci95"][1] - v["point"] for v in r]])
        ax.bar(np.arange(3) + (i - 0.5) * width, pts, width, yerr=err, capsize=2, color=c.COLORS["aug8" if i == 0 else "aug16"],
               label=label, error_kw={"linewidth": 0.7})
    ax.axhline(0.5, color="k", linestyle=":", linewidth=0.9, label="D3 \"effective\" threshold, $\\rho$ = 0.5")
    ax.axhline(0.2, color="k", linestyle="--", linewidth=0.7, label="D3 \"partially effective\" threshold, $\\rho$ = 0.2")
    ax.set_xticks(range(3), ["T16 (16 px)\n(D3 decision)", "R2 (2$^\\circ$)\n(descriptive)", "S1.02 (2 %)\n(descriptive)"])
    ax.set_ylabel(fs.axis_label("Recovery rate $\\rho$", "fraction"))
    ax.set_ylim(0, 1.5)   # headroom so the legend clears the error bars
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(loc="upper right", fontsize=fs.MIN_FONT_PT)
    fs.panel_labels(axes)
    print(c.save(fig, "fig05_augmentation"))


if __name__ == "__main__":
    main()
