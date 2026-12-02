#!/usr/bin/env python3
"""Fig. 6 (double column): same-observation queries. The same observed pair (A shifted by v, B) is queried in the frame of B (a) and of A (b).

Curves: clean-trained model without registration (swapped input order and chronological order), with phase correlation, with ECC,
with ECC after removing the native offset (diagnostic, dashed), oracle shift, and the reference-balanced model (no registration).
All points are mean of the two v2 seeds; shaded band = paired 95 % bootstrap interval (128 originals).
Horizontal shifts (0, 8, 16, 24 px) are connected; the diagonal (6, 6) shift is a separate open marker, not joined. Data: analysis/formal/d7/d7_curves.json."""
import numpy as np

import common as c
from common import fs

STYLE = [("reference_balanced_swapped_order", "Reference-balanced (ref. + common offset), no registration", "#E69F00", "-", "s"),
         ("clean_swapped_order", "Clean, no registration (swapped order)", "#999999", "-", "o"),
         ("clean_chronological_order", "Clean, no registration (chronological order)", "#D55E00", "-", "o"),
         ("clean_phase_correlation", "Clean + phase correlation", "#009E73", "-", "o"),
         ("clean_ecc", "Clean + ECC (label-assisted)", "#0072B2", "-", "o"),
         ("clean_ecc_native_offset_removed_diagnostic", "Clean + ECC (label-assisted), native offset removed (diagnostic)", "#0072B2", "--", "^"),
         ("oracle", "Oracle shift", "#000000", ":", None)]


def main():
    fs.apply()
    d = c.load(c.ANALYSIS / "formal" / "d7" / "d7_curves.json")
    x = np.array(d["shifts_px"])
    vectors = d["shift_vectors"]
    horizontal = [i for i, v in enumerate(vectors) if v[1] == 0]          # 0, 8, 16, 24 px along x: one connected family
    diagonal = [i for i, v in enumerate(vectors) if v[1] != 0]            # (6, 6): separate open marker, not joined
    horizontal = sorted(horizontal, key=lambda i: x[i])
    fig, axes = fs.figure("double", cols=2, height=3.1, sharey=True)
    for ax, ref, title in zip(axes, ("B", "A"), ("Query in the frame of B", "Query in the frame of A")):
        for key, label, color, ls, marker in STYLE:
            s = d["queries"][ref][key]
            y, lo, hi = (np.array(s[k]) for k in ("f1", "ci95_low", "ci95_high"))
            ax.fill_between(x[horizontal], lo[horizontal], hi[horizontal], color=color, alpha=0.12, linewidth=0)
            ax.plot(x[horizontal], y[horizontal], color=color, linestyle=ls, marker=marker, markersize=3, label=label)
            ax.errorbar(x[diagonal], y[diagonal], yerr=[y[diagonal] - lo[diagonal], hi[diagonal] - y[diagonal]], fmt=marker or "o", color=color,
                        markersize=4, markerfacecolor="white", markeredgewidth=0.8, elinewidth=0.6, linestyle="none")
        ax.set_title(title)
        ax.set_xlabel(fs.axis_label("Observed shift of A relative to B", "px"))
        ax.set_xticks([0, 8, 16, 24])
    axes[0].set_ylabel(fs.axis_label("Change-class F1", "%"))
    handles, labels = axes[1].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], color="#555555", marker="o", markerfacecolor="white", markersize=4, linestyle="none"))
    labels.append("open marker: diagonal shift (6, 6) px, not joined")
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=fs.MIN_FONT_PT)
    fs.panel_labels(axes)
    print(c.save(fig, "fig06_queries"))


if __name__ == "__main__":
    main()
