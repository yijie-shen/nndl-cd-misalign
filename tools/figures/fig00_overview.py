#!/usr/bin/env python3
"""Fig. 1 (double column): overview of the study, from the setting through the three scoring conventions
and the four research questions to the outputs. Schematic only; every number is the one stated in the
abstract and in the 'Answer to RQ' sentences of the report."""
import matplotlib.patches as mp

import common as c
from common import fs

F = fs.MIN_FONT_PT
EDGE = "#444444"
H = 39.1  # y extent in axis units; x extent is 100


def box(ax, x, y, w, h, face="#f4f4f4", edge=EDGE, lw=0.7):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                   linewidth=lw, edgecolor=edge, facecolor=face))


def arrow(ax, x0, y0, x1, y1, color=EDGE, lw=0.9):
    ax.add_patch(mp.FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                    linewidth=lw, color=color, shrinkA=0, shrinkB=0))


def txt(ax, x, y, s, **kw):
    kw.setdefault("fontsize", F)
    kw.setdefault("va", "top")
    kw.setdefault("linespacing", 1.18)
    ax.text(x, y, s, **kw)


def main():
    fs.apply()
    fig, ax = fs.figure("double", height=2.51)
    fig.set_layout_engine(None)
    ax.set_position([0.002, 0.004, 0.996, 0.992])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, H)
    ax.axis("off")

    top, bot = 38.5, 22.3  # first row
    # ---- 1. setting
    box(ax, 0.2, bot, 30.0, top - bot)
    txt(ax, 1.4, top - 1.0, "1  Setting", fontweight="bold")
    txt(ax, 1.4, top - 4.6,
        "LEVIR-CD: earlier image $A$, later image $B$;\n"
        "the label $Y$ lies in the frame of $B$\n"
        "Synthetic misregistration $T$: shift,\n"
        "rotation, scaling, local deformation\n"
        "Models: two BIT seeds, a Siamese CNN;\n"
        "fine-tuned BIT for reference queries")
    arrow(ax, 30.6, (top + bot) / 2, 33.0, (top + bot) / 2)

    # ---- 2. three conventions on the same predictions
    box(ax, 33.4, bot, 31.0, top - bot)
    txt(ax, 34.6, top - 1.0, "2  Score the same predictions three ways", fontweight="bold")
    rows = [("P1", "move $B$, keep $Y$  (as in NRCD)"),
            ("P2", "move $A$, keep $Y$"),
            ("P3", "move $B$, move $Y$ with it")]
    for i, (name, s) in enumerate(rows):
        yc = top - 7.0 - i * 3.9
        box(ax, 34.6, yc - 1.55, 4.6, 3.1, face=c.COLORS[name], edge=c.COLORS[name])
        ax.text(36.9, yc, name, ha="center", va="center", fontsize=F, fontweight="bold", color="white")
        ax.text(40.2, yc, s, va="center", fontsize=F)
    arrow(ax, 64.8, (top + bot) / 2, 67.2, (top + bot) / 2)

    # ---- frame share
    box(ax, 67.6, bot, 32.2, top - bot, face="#fdf1ea", edge=c.COLORS["P1"])
    txt(ax, 68.8, top - 1.0, "3  Loss and frame share", fontweight="bold")
    txt(ax, 68.8, top - 4.6,
        "loss $L$ = clean F1 $-$ perturbed F1\n"
        "P2, P3: genuine loss only\n"
        "P1: genuine loss + frame mismatch\n"
        "$\\mathrm{FS} = (L_{\\mathrm{P1}} - L_{\\mathrm{P2}})\\,/\\,L_{\\mathrm{P1}}$:\n"
        "share of the P1 loss due to the frame")

    # ---- 3. research questions
    rq_top, rq_bot = 20.9, 5.1
    ax.plot([0.2, 99.8], [21.6, 21.6], color="#bbbbbb", linewidth=0.6)
    rqs = [("RQ1  Frame effect", "How much of the P1 loss\ncomes from the label frame?",
            "about 99% at 8 px\n(94%\u201397% at 16 px),\ntwo BIT seeds and the CNN"),
           ("RQ2  Remedies under P2", "What recovers the genuine\nloss of 1.3\u20132.4 F1 points?",
            "ECC registration: 87%\u201394%\nwithout labels; augmentation\n62%; ORB lowers F1"),
           ("RQ3  Reference queries", "Output requested in the\nframe of $A$?",
            "input swap costs BIT 35\u201359\npoints; balanced fine-tuning\n69.6% to 86.7% F1"),
           ("RQ4  Generalization", "Do the findings carry over?",
            "yes across models, seeds\nand pipelines; all models\nfail zero-shot on S2Looking")]
    w, gap = 24.1, 1.1
    for i, (title, q, a) in enumerate(rqs):
        x = 0.2 + i * (w + gap)
        box(ax, x, rq_bot, w, rq_top - rq_bot, face="#eef3f8", edge=c.COLORS["P2"])
        txt(ax, x + 1.1, rq_top - 0.9, title, fontweight="bold", color=c.COLORS["P2"])
        txt(ax, x + 1.1, rq_top - 4.1, q, style="italic")
        ax.plot([x + 1.1, x + w - 1.1], [rq_top - 9.3, rq_top - 9.3], color="#9fb7cf", linewidth=0.5)
        txt(ax, x + 1.1, rq_top - 9.9, a)

    # ---- 4. outputs
    box(ax, 0.2, 0.3, 99.6, 3.6, face="#eaf5ef", edge=c.COLORS["P3"])
    ax.text(50.0, 2.1,
            "Outputs: an evaluation protocol (P1, P2, P3), the frame-share diagnostic "
            "and a checklist for misalignment benchmarks (Section V)",
            ha="center", va="center", fontsize=F, fontweight="bold")
    for i in range(4):
        xc = 0.2 + i * (w + gap) + w / 2
        arrow(ax, xc, rq_bot - 0.1, xc, 4.0, lw=0.7)
    print(c.save(fig, "fig00_overview"))


if __name__ == "__main__":
    main()
