#!/usr/bin/env python3
"""Fig. 7 (single column): clean F1 with input order (A,B) and swapped (B,A), three models, common valid area, 95 % intervals.
Data: analysis/formal/d6/d6.json -> models.<tag>.common_valid.{F1_AB, F1_AB_ci95, F1_BA, F1_BA_ci95}."""
import numpy as np

import common as c
from common import fs


def main():
    fs.apply()
    d = c.load(c.ANALYSIS / "formal" / "d6" / "d6.json")["models"]
    tags = [("bit_seed0", "BIT\nseed 0"), ("bit_seed1", "BIT\nseed 1"), ("base_seed0", "Base CNN\nseed 0")]
    fig, ax = fs.figure("single", height=2.2)
    width = 0.36
    for i, (key, label, color) in enumerate((("AB", "Order (A, B)", c.COLORS["P2"]), ("BA", "Order (B, A)", c.COLORS["P1"]))):
        pts = np.array([d[t]["common_valid"][f"F1_{key}"] for t, _ in tags])
        ci = np.array([d[t]["common_valid"][f"F1_{key}_ci95"] for t, _ in tags])
        bars = ax.bar(np.arange(3) + (i - 0.5) * width, pts, width, color=color, label=label,
                      yerr=[pts - ci[:, 0], ci[:, 1] - pts], capsize=2, error_kw={"linewidth": 0.7})
        for b, v in zip(bars, pts):
            ax.text(b.get_x() + b.get_width() / 2, 2, f"{v:.1f}", ha="center", va="bottom", color="white", fontsize=fs.MIN_FONT_PT)
    ax.set_xticks(range(3), [lbl for _, lbl in tags])
    ax.set_ylabel(fs.axis_label("Clean change-class F1", "%"))
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(loc="upper right", ncol=2)
    print(c.save(fig, "fig07_order"))


if __name__ == "__main__":
    main()
