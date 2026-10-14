#!/usr/bin/env python3
"""Intersect V3 common validity with every P3 warped-label validity mask."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from make_perturb import CONDITIONS


def intersect_masks(original, others):
    common = original.copy()
    for mask in others:
        common &= mask
    return common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3-valid", type=Path, required=True)
    parser.add_argument("--warped-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    names = sorted(p.name for p in args.v3_valid.glob("*.png"))
    if len(names) != 128:
        raise ValueError(f"expected 128 common masks, got {len(names)}")
    args.output.mkdir(parents=True)
    old_pixels = new_pixels = 0
    reduced = 0
    for name in names:
        with Image.open(args.v3_valid / name) as image:
            original = np.asarray(image.convert("L")) > 0
        masks = []
        for condition in CONDITIONS:
            with Image.open(args.warped_labels / condition / "valid" / name) as image:
                masks.append(np.asarray(image.convert("L")) > 0)
        common = intersect_masks(original, masks)
        reduced += int(np.any(common != original))
        old_pixels += int(original.sum())
        new_pixels += int(common.sum())
        Image.fromarray(common.astype(np.uint8) * 255).save(args.output / name)
    report = {"originals": len(names), "old_pixels": old_pixels, "new_pixels": new_pixels,
              "reduced_originals": reduced, "requires_rescore_old_p1": bool(reduced)}
    (args.output / "intersection_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
