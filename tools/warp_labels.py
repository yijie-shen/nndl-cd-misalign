#!/usr/bin/env python3
"""Warp binary LEVIR labels into each perturbed B frame using saved V3 transforms."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tools.make_perturb import CONDITIONS


def warp_label(label, meta):
    label = (np.asarray(label, dtype=np.uint8) // 255) * 255
    h, w = label.shape
    source_valid = np.full((h, w), 255, np.uint8)
    if meta["kind"] == "clean":
        return label.copy(), source_valid
    if meta["kind"] == "local":
        grid = np.asarray(meta["control_grid"], dtype=np.float32)
        field = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        field *= float(meta["max_displacement"]) / np.max(np.linalg.norm(field, axis=2))
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x, map_y = xx - field[:, :, 0], yy - field[:, :, 1]
        warped = cv2.remap(label, map_x, map_y, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.remap(source_valid, map_x, map_y, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        matrix = np.asarray(meta["matrix"], dtype=np.float32)
        warped = cv2.warpAffine(label, matrix, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.warpAffine(source_valid, matrix, (w, h), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, cv2.erode(valid, np.ones((3, 3), np.uint8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="local smoke test only")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    names = sorted(p.name for p in args.labels.glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    elif len(names) != 128:
        raise ValueError(f"expected 128 test originals, got {len(names)}")
    for condition in CONDITIONS:
        (args.output / condition / "label").mkdir(parents=True)
        (args.output / condition / "valid").mkdir()
        for name in names:
            with Image.open(args.labels / name) as image:
                label = np.asarray(image.convert("L"))
            if label.shape != (1024, 1024):
                raise ValueError(f"wrong label shape: {name}: {label.shape}")
            meta = json.loads((args.params / condition / f"{Path(name).stem}.json").read_text())
            if meta["condition"] != condition or meta["name"] != name:
                raise ValueError(f"parameter identity mismatch: {condition}/{name}")
            warped, valid = warp_label(label, meta)
            Image.fromarray(warped).save(args.output / condition / "label" / name)
            Image.fromarray(valid).save(args.output / condition / "valid" / name)
    print(f"warped {len(CONDITIONS)} conditions × {len(names)} labels")


if __name__ == "__main__":
    main()
