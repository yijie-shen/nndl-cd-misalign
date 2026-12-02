#!/usr/bin/env python3
"""Fig. 4 (single column): qualitative P1 vs P3 for BIT seed 0 at T16 (16 px), rows = two originals.

Selection: the first two entries of `random_originals` in analysis/l5/gallery_own_T16.json (rule from L5: numpy default_rng(2026) draw from
originals with >= 5000 changed pixels, fixed before any prediction was looked at). The crop shown is the 512x512 window with the most
changed pixels. Columns: B′ with the label in the A frame and the P1 prediction; B′ with the warped label and the P3 prediction.
Data: results/v3p_download (BIT seed 0 predictions, local), params_p1, data/levir_prepared."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import common as c
from common import fs
from analyze import assemble  # noqa: E402
from make_perturb import image_parameters, transform  # noqa: E402
from warp_labels import warp_label  # noqa: E402

DATA = c.ROOT / "data" / "levir_prepared" / "levir_1024" / "test"
RESULTS = c.ROOT / "results" / "v3p_download"
CONDITION = "T16"
WINDOW = 512


TARGET_RGB = (0x00, 0x72, 0xB2)       # Okabe-Ito blue: label contour (target)
PRED_RGB = (0xE6, 0x9F, 0x00)         # Okabe-Ito orange: prediction contour


def contour_overlay(image, pred, target):
    """Target contour (blue) first, prediction contour (orange) on top; colour-blind-safe pair."""
    out = image.copy()
    for mask, color in ((target, TARGET_RGB), (pred, PRED_RGB)):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, color, 2)
    return out


def best_window(label):
    best, where = -1, (0, 0)
    for r in range(0, 1024 - WINDOW + 1, 128):
        for col in range(0, 1024 - WINDOW + 1, 128):
            n = int(label[r:r + WINDOW, col:col + WINDOW].sum())
            if n > best:
                best, where = n, (r, col)
    return where


def main():
    fs.apply()
    names = c.load(c.ANALYSIS / "l5" / "gallery_own_T16.json")["random_originals"][:2]
    fig, axes = fs.figure("single", rows=2, cols=3, height=2.7)
    for row, name in enumerate(names):
        a = np.asarray(Image.open(DATA / "A" / name).convert("RGB"))
        b = np.asarray(Image.open(DATA / "B" / name).convert("RGB"))
        y = np.asarray(Image.open(DATA / "label" / name)) == 255
        b_pert, _, _ = transform(b, CONDITION, image_parameters(name))
        meta = json.loads((RESULTS / "params_p1" / CONDITION / f"{Path(name).stem}.json").read_text())
        y3 = warp_label((y * 255).astype(np.uint8), meta)[0] > 0
        p1 = assemble(RESULTS / f"v3p_own_P1_{CONDITION}" / "pred", name)
        p3 = assemble(RESULTS / f"v3p_own_P3_{CONDITION}" / "pred", name)
        r, col = best_window(y)
        win = (slice(r, r + WINDOW), slice(col, col + WINDOW))
        none = np.zeros_like(y)
        images = [contour_overlay(b[win], none[win], y[win]), contour_overlay(b_pert[win], p1[win], y[win]),
                  contour_overlay(b_pert[win], p3[win], y3[win])]
        titles = ["Clean $B$, label", "P1: $B′$, $Y$", "P3: $B′$, $T(Y)$"]
        for ax, img, title in zip(axes[row], images, titles):
            ax.imshow(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=fs.MIN_FONT_PT, pad=2)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], color="#0072B2", linewidth=1.6, label="label contour (target, blue)"),
                        Line2D([0], [0], color="#E69F00", linewidth=1.6, label="prediction contour (orange)")],
               loc="outside lower center", ncol=2, fontsize=fs.MIN_FONT_PT)
    fs.panel_labels(axes)
    print(names, c.save(fig, "fig04_qualitative"))


if __name__ == "__main__":
    main()
