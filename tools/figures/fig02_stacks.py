#!/usr/bin/env python3
"""Fig. 2 (double column): the two evaluation stacks and the equivalence 'reference A, u = 0  ==  P1 with swapped input order'.

Schematic only (no data). Content follows the protocol definitions: S stack (256-px tiles of 1024-px
originals; P1 perturbs B, P2 perturbs A, P3 perturbs B and warps the label); R stack (translation on the original frame, 256 core + 32 halo,
scored on [32, 992)^2)."""
import matplotlib.patches as mp

import common as c
from common import fs


def box(ax, x, y, w, h, text, face="#f2f2f2", edge="#444444", fontsize=fs.MIN_FONT_PT, weight="normal"):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.8", linewidth=0.7, edgecolor=edge, facecolor=face))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, linespacing=1.15)


def arrow(ax, x0, y0, x1, y1, color="#444444", style="-|>", lw=0.8, ls="-"):
    ax.add_patch(mp.FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, linewidth=lw, color=color, linestyle=ls))


def main():
    fs.apply()
    fig, ax = fs.figure("double", height=3.35)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 47)
    ax.axis("off")
    # ---- (a) S stack
    ax.text(0, 46, "(a) S stack: 256-px tiles of 1024-px originals", fontsize=fs.MIN_FONT_PT, fontweight="bold", va="top")
    heads = [(2, "Convention"), (12, "Perturbed"), (24, "Model input"), (36, "Label used")]
    for x, t in heads:
        ax.text(x, 41, t, fontsize=fs.MIN_FONT_PT, fontweight="bold", va="center")
    rows = [("P1", c.COLORS["P1"], "B  (to $B'$)", "$(A,\\,B')$", "$Y$, unchanged\n(matches unshifted A)"),
            ("P2", c.COLORS["P2"], "A  (to $A'$)", "$(A',\\,B)$", "$Y$, unchanged\n(matches B)"),
            ("P3", c.COLORS["P3"], "B  (to $B'$)", "$(A,\\,B')$", "$T(Y)$\n(follows $B'$)")]
    for i, (name, color, pert, inp, lab) in enumerate(rows):
        y = 34 - i * 8
        box(ax, 1.2, y - 2.4, 6.2, 4.8, name, face=color, edge=color, weight="bold")
        ax.texts[-1].set_color("white")
        ax.text(12, y, pert, fontsize=fs.MIN_FONT_PT, va="center")
        ax.text(24, y, inp, fontsize=fs.MIN_FONT_PT, va="center")
        ax.text(36, y, lab, fontsize=fs.MIN_FONT_PT, va="center", linespacing=1.15)
    ax.text(0, 9.2, "scored in the common valid area (129,578,755 px);\n14 conditions: T1-T16, R0.5-R2, S1.01-S1.02, L2-L8",
            fontsize=fs.MIN_FONT_PT, va="top", linespacing=1.2)
    # ---- (b) R stack
    ax.plot([52, 52], [3, 45], color="#bbbbbb", linewidth=0.6)
    ax.text(54, 46, "(b) R stack: transform on the original frame", fontsize=fs.MIN_FONT_PT, fontweight="bold", va="top")
    box(ax, 54, 33, 13, 6, "original frames\n$A$, $B$, $Y$\n(1024 px)")
    box(ax, 71, 33, 13, 6, "$T_u$ on reference,\n$T_{u+v}$ on source,\n$Y_R = T_u(Y)$")
    box(ax, 87, 33, 11.5, 6, "core 256 px\n+ halo 32 px\n(320 px input)")
    arrow(ax, 67.5, 36, 70.5, 36)
    arrow(ax, 84.5, 36, 86.5, 36)
    box(ax, 87, 22.5, 11.5, 5.5, "model\n(source, ref)")
    box(ax, 71, 22.5, 13, 5.5, "score on\n$[32,\\,992)^2$")
    arrow(ax, 92.7, 32.5, 92.7, 28.6)
    arrow(ax, 87, 25.2, 84.6, 25.2)
    # ---- equivalence banner
    ax.add_patch(mp.FancyBboxPatch((54, 1.5), 44.5, 19, boxstyle="round,pad=0.2,rounding_size=1.0", linewidth=0.9,
                                   edgecolor=c.COLORS["P1"], facecolor="#fdf1ea"))
    ax.text(76.2, 18.4, "Equivalence", ha="center", va="center", fontsize=fs.MIN_FONT_PT, fontweight="bold")
    ax.text(76.2, 11.8, "reference $A$, $u=0$: pair $(A,\\,T_vB)$, label $Y$ unchanged\n"
                        "$\\equiv$ P1 images and label, input order swapped:\n"
                        "model sees $(T_vB,\\,A)$; keeping the\n"
                        "chronological order $(A,\\,T_vB)$ is exactly P1",
            ha="center", va="center", fontsize=fs.MIN_FONT_PT, linespacing=1.3)
    ax.text(76.2, 3.7, "Order swap: BIT asymmetric, Base CNN symmetric (D6)", ha="center", va="center",
            fontsize=fs.MIN_FONT_PT, style="italic")
    print(c.save(fig, "fig02_stacks"))


if __name__ == "__main__":
    main()
