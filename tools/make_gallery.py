#!/usr/bin/env python3
"""L5: qualitative gallery for one model under P1 / P2 / P3 at one translation condition.

Selection rule (fixed before looking at any prediction, repeated in the figure caption):
  * 6 test originals drawn with numpy default_rng(2026) from those with >= 5000 changed label pixels;
  * plus 1 'worst case' original: the largest per-original P1 F1 loss at the chosen condition (rule, not hand-picked).
Columns: clean B with label (green) | P1 | P2 | P3 shown on the image that the protocol feeds the network as the
perturbed input (B' for P1/P3, A' for P2), prediction contour red, protocol target label green.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from analyze import assemble, f1, load_cm
from make_perturb import image_parameters, transform
from warp_labels import warp_label

MIN_LABEL_PIXELS = 5000


def contour_overlay(image, pred, target):
    out = image.copy()
    for mask, color in ((target, (0, 255, 0)), (pred, (255, 0, 0))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, color, 2)
    return out


def select(names, label_pixels, p1_loss, seed=2026, count=6):
    eligible = [n for n in names if label_pixels[n] >= MIN_LABEL_PIXELS]
    rng = np.random.default_rng(seed)
    random_part = [eligible[i] for i in sorted(rng.choice(len(eligible), size=count, replace=False))]
    worst = max((n for n in names if n in p1_loss), key=lambda n: p1_loss[n])
    return random_part, worst


def per_original_f1(path):
    names, originals, cm = load_cm(Path(path) / "cm_per_image.npz")
    unique = np.unique(originals)
    return unique.tolist(), np.stack([cm[originals == o].sum(axis=0) for o in unique])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--condition", default="T16")
    parser.add_argument("--data", type=Path, required=True, help="levir_1024/test")
    parser.add_argument("--params", type=Path, required=True, help="params_p1 (shared with P2)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cond = args.condition
    names, clean = per_original_f1(args.results / f"v3p_{args.tag}_P1_clean")
    _, p1 = per_original_f1(args.results / f"v3p_{args.tag}_P1_{cond}")
    loss = f1(clean) - f1(p1)
    label_pixels = {n: int((np.asarray(Image.open(args.data / "label" / n)) == 255).sum()) for n in names}
    chosen, worst = select(names, label_pixels, dict(zip(names, loss)))
    rows = chosen + [worst]
    tiles = []
    for name in rows:
        a, b = (np.asarray(Image.open(args.data / d / name).convert("RGB")) for d in ("A", "B"))
        label = np.asarray(Image.open(args.data / "label" / name)) == 255
        meta = json.loads((args.params / cond / f"{Path(name).stem}.json").read_text())
        b_pert, _, _ = transform(b, cond, image_parameters(name))
        a_pert, _, _ = transform(a, cond, image_parameters(name))
        label_p3 = warp_label((label * 255).astype(np.uint8), meta)[0] > 0
        preds = {p: assemble(args.results / f"v3p_{args.tag}_{p}_{cond}" / "pred", name) for p in ("P1", "P2", "P3")}
        row = [contour_overlay(b, np.zeros_like(label), label),
               contour_overlay(b_pert, preds["P1"], label),
               contour_overlay(a_pert, preds["P2"], label),
               contour_overlay(b_pert, preds["P3"], label_p3)]
        tiles.append(np.hstack([cv2.resize(t, (256, 256), interpolation=cv2.INTER_AREA) for t in row]))
    canvas = np.vstack(tiles)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(args.output, optimize=True, **({"quality": 90} if args.output.suffix.lower() in (".jpg", ".jpeg") else {}))
    (args.output.with_suffix(".json")).write_text(json.dumps(
        {"tag": args.tag, "condition": cond, "random_rule": "default_rng(2026), >=5000 label px, 6 originals",
         "random_originals": chosen, "worst_case_original_by_P1_loss": worst,
         "columns": ["clean B + label", "P1 (B' input, label in B)", "P2 (A' input, label in B)",
                     "P3 (B' input, warped label)"]}, indent=2) + "\n")
    print(rows)


if __name__ == "__main__":
    main()
