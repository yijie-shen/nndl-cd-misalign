#!/usr/bin/env python3
"""Fig. 8 (single column): S2Looking zero-shot precision-recall over thresholds 0.1-0.9 (reference B, zero shift), (b) F1 vs threshold. Stars in (a) mark threshold 0.5.
Data: analysis/formal/l9/l9.json -> models.<name>.conditions.B_u0_0_v0_0_none.{precision, recall, f1}; thresholds."""
import common as c
from common import fs

SHOW = [("official_external_controls", "Official weights", "#000000", "-"),
        ("canonical_clean_s2027", "v2 clean, seed 2027", "#0072B2", "-"), ("canonical_clean_s2028", "v2 clean, seed 2028", "#0072B2", "--"),
        ("reference_balanced_s2027", "v2 ref.-balanced, seed 2027", "#D55E00", "-"),
        ("reference_balanced_s2028", "v2 ref.-balanced, seed 2028", "#D55E00", "--")]


def main():
    fs.apply()
    d = c.load(c.ANALYSIS / "formal" / "l9" / "l9.json")
    thr = d["thresholds"]
    fig, axes = fs.figure("single", rows=2, height=4.6)
    for key, label, color, ls in SHOW:
        cond = d["models"][key]["conditions"]["B_u0_0_v0_0_none"]
        rec = [100 * v for v in cond["recall"]]
        pre = [100 * v for v in cond["precision"]]
        axes[0].plot(rec, pre, color=color, linestyle=ls, marker="o", markersize=2.5, label=label)
        axes[0].plot(rec[4], pre[4], marker="*", markersize=7, color=color, markeredgecolor="k", markeredgewidth=0.4, linestyle="none")
        axes[1].plot(thr, [100 * v for v in cond["f1"]], color=color, linestyle=ls, marker="o", markersize=2.5)
    axes[0].set_xlabel(fs.axis_label("Recall", "%"))
    axes[0].set_ylabel(fs.axis_label("Precision", "%"))
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], marker="*", markersize=7, color="w", markerfacecolor="#999999", markeredgecolor="k", markeredgewidth=0.4))
    labels.append("(a) star: threshold 0.5")
    axes[1].legend(handles, labels, loc="upper right", fontsize=fs.MIN_FONT_PT, handlelength=1.4)
    axes[1].set_ylim(0, 21.5)
    axes[1].set_xlabel("Threshold on change probability")
    axes[1].set_ylabel(fs.axis_label("Change-class F1", "%"))
    fs.panel_labels(axes)
    print(c.save(fig, "fig08_s2looking"))


if __name__ == "__main__":
    main()
