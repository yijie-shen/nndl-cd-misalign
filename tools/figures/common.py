"""Shared helpers for the report figures: paths, colours, JSON loading, saving (vector PDF + PNG preview)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import fig_style as fs  # noqa: E402

REPORT_FIGURES = ROOT.parent / "report" / "figures"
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
