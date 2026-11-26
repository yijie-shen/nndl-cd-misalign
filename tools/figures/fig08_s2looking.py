#!/usr/bin/env python3
"""Fig. 8 (single column): S2Looking zero-shot precision-recall over thresholds 0.1-0.9 (reference B, zero shift), (b) F1 vs threshold. Stars in (a) mark threshold 0.5.
Data: analysis/formal/l9/l9.json -> models.<name>.conditions.B_u0_0_v0_0_none.{precision, recall, f1}; thresholds.
S-stack models (added afterwards, exploratory): analysis/s2looking_s_stack/summary.json -> models.<name>.R (same R-stack protocol)."""
import common as c
from common import fs

SHOW = [("official_external_controls", "Official weights", "#000000", "-"),
        ("canonical_clean_s2027", "v2 clean, seed 2027", "#0072B2", "-"), ("canonical_clean_s2028", "v2 clean, seed 2028", "#0072B2", "--"),
        ("reference_balanced_s2027", "v2 ref.-balanced, seed 2027", "#D55E00", "-"),
        ("reference_balanced_s2028", "v2 ref.-balanced, seed 2028", "#D55E00", "--")]
SHOW_S = [("bit_seed0", "S: BIT seed 0", "#009E73", "-"), ("bit_seed1", "S: BIT seed 1", "#009E73", "--"),
          ("base_cnn", "S: Base CNN", "#CC79A7", "-"), ("aug8", "S: AUG8", "#E69F00", "--"), ("aug16", "S: AUG16", "#E69F00", "-")]


def main():
    fs.apply()
    d = c.load(c.ANALYSIS / "formal" / "l9" / "l9.json")
    thr = d["thresholds"]
    fig, axes = fs.figure("single", rows=2, height=4.6)
    s_stack = c.load(c.ANALYSIS / "s2looking_s_stack" / "summary.json")["models"]
    curves = [(d["models"][k]["conditions"]["B_u0_0_v0_0_none"], label, color, ls) for k, label, color, ls in SHOW]
    curves += [(s_stack[k]["R"], label, color, ls) for k, label, color, ls in SHOW_S]
    for cond, label, color, ls in curves:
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
    axes[1].legend(handles, labels, loc="upper right", fontsize=fs.MIN_FONT_PT, handlelength=1.4, ncol=2, columnspacing=0.8)
    axes[1].set_ylim(0, 37)
    axes[1].set_xlabel("Threshold on change probability")
    axes[1].set_ylabel(fs.axis_label("Change-class F1", "%"))
    fs.panel_labels(axes)
    print(c.save(fig, "fig08_s2looking"))


if __name__ == "__main__":
    main()
