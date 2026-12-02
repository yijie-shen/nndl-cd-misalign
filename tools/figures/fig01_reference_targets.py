#!/usr/bin/env python3
"""Fig. 1 (single column): one observed image pair, two reference targets.

Selection rule (deterministic, no model involved): among the 128 test originals with >= 5000 changed label pixels take the one with the
median changed-pixel count (lower median on ties); show the 256x256 tile of that image with the most changed pixels.
A is shifted by +16 px (right) to give the observed pair (A′, B). Target for reference B = Y; target for reference A = T_v(Y).
Data: data/levir_prepared/levir_1024/test (A, B, label)."""
import cv2
import numpy as np
from PIL import Image

import common as c
from common import fs

DATA = c.ROOT / "data" / "levir_prepared" / "levir_1024" / "test"
SHIFT = (16, 0)
MIN_PIXELS = 5000


def contour(image, mask, color=(0, 220, 0)):
    out = image.copy()
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, found, -1, color, 2)
    return out


def choose():
    names = sorted(p.name for p in (DATA / "A").glob("*.png"))
    counts = {n: int((np.asarray(Image.open(DATA / "label" / n)) == 255).sum()) for n in names}
    eligible = sorted((n for n in names if counts[n] >= MIN_PIXELS), key=lambda n: (counts[n], n))
    return eligible[(len(eligible) - 1) // 2], counts


def tile_origin(label):
    best, where = -1, (0, 0)
    for r in range(4):
        for col in range(4):
            n = int(label[r * 256:(r + 1) * 256, col * 256:(col + 1) * 256].sum())
            if n > best:
                best, where = n, (r * 256, col * 256)
    return where


def main():
    fs.apply()
    name, _ = choose()
    a = np.asarray(Image.open(DATA / "A" / name).convert("RGB"))
    b = np.asarray(Image.open(DATA / "B" / name).convert("RGB"))
    y = np.asarray(Image.open(DATA / "label" / name)) == 255
    matrix = np.float32([[1, 0, SHIFT[0]], [0, 1, SHIFT[1]]])
    warp = lambda im, flag: cv2.warpAffine(im, matrix, (1024, 1024), flags=flag)
    a_obs = warp(a, cv2.INTER_LINEAR)
    y_shift = warp(y.astype(np.uint8), cv2.INTER_NEAREST) > 0
    r0, c0 = tile_origin(y)
    crop = lambda im: im[r0:r0 + 256, c0:c0 + 256]
    fig, axes = fs.figure("single", rows=2, cols=2, height=3.55)
    panels = [(crop(a_obs), "Observed $A′$ (shifted +16 px)"), (crop(b), "Observed $B$"),
              (contour(crop(b), crop(y)), "Target, reference $B$: $Y$"),
              (contour(crop(a_obs), crop(y_shift), (230, 30, 30)), "Target, reference $A$: $T_v(Y)$")]
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=fs.MIN_FONT_PT, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    fs.panel_labels(axes)
    (c.REPORT_FIGURES.parent / "figures").mkdir(exist_ok=True)
    print(name, (r0, c0), c.save(fig, "fig01_reference_targets"))


if __name__ == "__main__":
    main()
