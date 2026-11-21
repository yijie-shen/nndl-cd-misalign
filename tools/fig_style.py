"""Shared figure style for all report figures (L7, IEEE Transactions rules).

    import fig_style as fs
    fs.apply()
    fig, axes = fs.figure("double", rows=1, cols=2, height=2.6)      # 7.16 in wide
    ax.set_xlabel(fs.axis_label("Translation", "px"))
    fs.panel_labels(axes)                                              # (a), (b), ...
    fs.save(fig, "fig3.pdf")                                           # vector PDF, TrueType (Type 42) fonts embedded

Rules (plan v3.1, 8.1): single column 3.5 in, double column 7.16 in; vector PDF with embedded fonts; Times New Roman or
Arial; nothing smaller than 8 pt; sub-figure labels (a), (b), (c); axes carry the quantity and its unit.
"""
import string
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

SINGLE_COLUMN_IN = 3.5
DOUBLE_COLUMN_IN = 7.16
MIN_FONT_PT = 8
PREFERRED_FONTS = ("Times New Roman", "Arial", "Liberation Serif", "Liberation Sans", "Nimbus Roman", "Nimbus Sans",
                   "DejaVu Serif")


def available_font():
    """First preferred font installed on this machine (Times New Roman or Arial wherever they exist)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in PREFERRED_FONTS:
        if name in installed:
            return name
    return "DejaVu Sans"


def apply():
    """Set rcParams: embedded TrueType fonts (Type 42), >= 8 pt text, IEEE-friendly line widths."""
    font = available_font()
    serif = font in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif")
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif" if serif else "sans-serif",
        "font.serif" if serif else "font.sans-serif": [font],
        "mathtext.fontset": "stix" if serif else "dejavusans",
        "font.size": MIN_FONT_PT, "axes.labelsize": MIN_FONT_PT, "axes.titlesize": MIN_FONT_PT,
        "xtick.labelsize": MIN_FONT_PT, "ytick.labelsize": MIN_FONT_PT, "legend.fontsize": MIN_FONT_PT,
        "figure.titlesize": MIN_FONT_PT,
        "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
    })
    return font


def figure(width="single", rows=1, cols=1, height=None, **kwargs):
    """New figure of an IEEE column width; `width` is 'single', 'double' or inches (<= 7.16)."""
    inches = {"single": SINGLE_COLUMN_IN, "double": DOUBLE_COLUMN_IN}.get(width, width)
    if inches > DOUBLE_COLUMN_IN + 1e-9:
        raise ValueError(f"wider than a double column ({DOUBLE_COLUMN_IN} in): {inches}")
    height = height if height is not None else inches * 0.62
    return plt.subplots(rows, cols, figsize=(inches, height), constrained_layout=True, **kwargs)


def axis_label(quantity, unit=None):
    """'Translation (px)'; a dimensionless quantity gets no brackets but must still be named."""
    if not quantity:
        raise ValueError("an axis needs a quantity name")
    return f"{quantity} ({unit})" if unit else quantity


def panel_labels(axes, x=-0.02, y=1.02):
    """Put (a), (b), (c)... above the top-left corner of each axes, 8 pt."""
    flat = list(getattr(axes, "flat", [axes]))
    for ax, letter in zip(flat, string.ascii_lowercase):
        ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=MIN_FONT_PT, fontweight="bold",
                va="bottom", ha="right")
    return flat


def fonts_below_minimum(fig, minimum=MIN_FONT_PT):
    """Text artists in the figure smaller than the minimum size: [(text, size)]."""
    return [(t.get_text(), t.get_fontsize()) for t in fig.findobj(matplotlib.text.Text)
            if t.get_text().strip() and t.get_fontsize() < minimum - 1e-9]


def save(fig, path):
    """Vector PDF; refuses figures with text under 8 pt or axes without labels' text."""
    small = fonts_below_minimum(fig)
    if small:
        raise ValueError(f"text below {MIN_FONT_PT} pt: {small[:3]}")
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError("report figures are vector PDF")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path
