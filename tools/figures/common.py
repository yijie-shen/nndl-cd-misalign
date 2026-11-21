"""Shared helpers for the report figures: paths, colours, JSON loading, saving (vector PDF + PNG preview)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import fig_style as fs  # noqa: E402

import os
REPORT_FIGURES = Path(os.environ["REPORT_FIGURES"]) if os.environ.get("REPORT_FIGURES") else ROOT.parent / "report" / "figures"
ANALYSIS = ROOT / "analysis"
# Okabe-Ito colour-blind-safe palette
COLORS = {"P1": "#D55E00", "P2": "#0072B2", "P3": "#009E73", "gray": "#7a7a7a", "black": "#000000",
          "aug8": "#E69F00", "aug16": "#CC79A7"}
LABELS = {"P1": "P1 (B perturbed, label in A frame)", "P2": "P2 (A perturbed, label in B frame)",
          "P3": "P3 (B perturbed, label follows B')"}
CONDITIONS = ["clean", "T1", "T2", "T4", "T8", "T16", "R0.5", "R1", "R2", "S1.01", "S1.02", "L2", "L4", "L8"]


def load(path):
    return json.loads(Path(path).read_text())


def displacement():
    return load(ANALYSIS / "formal" / "displacement.json")["mean_displacement_px"]


def save(fig, name):
    """Write report/figures/<name>.pdf (vector, embedded fonts) and a PNG preview next to it."""
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT_FIGURES / f"{name}.png", dpi=200)
    return fs.save(fig, REPORT_FIGURES / f"{name}.pdf")


FAMILY_MARKERS = {"T": "o", "R": "^", "S": "s", "L": "D"}
FAMILY_NAMES = {"T": "translation (T, connected)", "R": "rotation (R)", "S": "scale (S)", "L": "local deformation (L)"}
T_ORDER = ["clean", "T1", "T2", "T4", "T8", "T16"]


def plot_by_family(ax, rows, disp, color, label=None, linestyle="-", band_alpha=0.18, markersize=3.2, show_ci=True):
    """Draw 95 % intervals and points for one model/convention.

    Only the translation family (clean, T1..T16) is connected by a line and shaded; rotation, scale and local conditions are
    separate marker types with vertical interval bars, so points of different families are not read as one dose-response curve."""
    import numpy as np
    x = np.array([disp[k] for k in T_ORDER])
    y = np.array([rows[k]["f1"] for k in T_ORDER])
    lo = np.array([rows[k]["f1_ci95"][0] for k in T_ORDER])
    hi = np.array([rows[k]["f1_ci95"][1] for k in T_ORDER])
    if band_alpha and show_ci:
        ax.fill_between(x, lo, hi, color=color, alpha=band_alpha, linewidth=0)
    ax.plot(x, y, color=color, linestyle=linestyle, marker="o", markersize=markersize, label=label)
    for family in ("R", "S", "L"):
        keys = [k for k in CONDITIONS if k.startswith(family)]
        xs = np.array([disp[k] for k in keys])
        ys = np.array([rows[k]["f1"] for k in keys])
        err = (np.array([[rows[k]["f1"] - rows[k]["f1_ci95"][0] for k in keys], [rows[k]["f1_ci95"][1] - rows[k]["f1"] for k in keys]])
               if show_ci else None)
        ax.errorbar(xs, ys, yerr=err, fmt=FAMILY_MARKERS[family], color=color, markersize=markersize + 0.8, markerfacecolor="white",
                    markeredgewidth=0.8, elinewidth=0.6, capsize=0, linestyle="none")


def family_legend(ax, loc="lower left", **kwargs):
    """Legend for marker shapes (grey), to be used next to a colour legend."""
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color="#555555", marker="o", markersize=3.2, label=FAMILY_NAMES["T"])]
    handles += [Line2D([0], [0], color="#555555", marker=FAMILY_MARKERS[f], markersize=4, markerfacecolor="white", linestyle="none",
                       label=FAMILY_NAMES[f]) for f in ("R", "S", "L")]
    return ax.legend(handles=handles, loc=loc, **kwargs)
