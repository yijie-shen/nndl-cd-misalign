#!/usr/bin/env python3
"""V9: audit official WHU whole images and sample nonoverlapping 1024 tiles."""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from label_frame import best_boundary_offset, estimate_shift


def members(archive):
    found = {}
    for item in archive.infolist():
        path = item.filename
        if not path.endswith(".tif"):
            continue
        for split in ("train", "test"):
            if f"/change_label/{split}/change_label.tif" in path:
                found[(split, "label")] = item
            for year, kind in (("2012", "A"), ("2016", "B")):
                if f"/{year}/whole_image/{split}/image/{year}_{split}.tif" in path:
                    found[(split, kind)] = item
    if len(found) != 6:
        raise ValueError(f"expected six whole-image TIFFs, found {list(found)}")
    return found


def open_tiff(path):
    try:
        return tifffile.memmap(path)
    except ValueError:
        # The official change-label TIFF uses LZW; Pillow reads it without imagecodecs.
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as image:
            return np.asarray(image).copy()


def gray_tile(tile):
    if tile.ndim == 2:
        return tile.astype(np.float32) / 255
    return cv2.cvtColor(tile[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.zip.stat().st_size != 5_838_920_506:
        raise ValueError("WHU archive byte count differs from V6 audit")
    rows, audit = [], {}
    with zipfile.ZipFile(args.zip) as archive, tempfile.TemporaryDirectory(prefix="nndl_whu_") as temp:
        source = members(archive)
        arrays = {}
        for key, item in source.items():
            target = Path(temp) / f"{key[0]}_{key[1]}.tif"
            with archive.open(item) as stream, target.open("wb") as out:
                import shutil
                shutil.copyfileobj(stream, out)
            arrays[key] = open_tiff(target)
        candidates = []
        for split in ("train", "test"):
            a, b, label = (arrays[(split, kind)] for kind in ("A", "B", "label"))
            if a.shape[:2] != b.shape[:2] or a.shape[:2] != label.shape[:2]:
                raise ValueError(f"whole-image shape mismatch in {split}: {a.shape}, {b.shape}, {label.shape}")
            h, w = label.shape[:2]
            audit[split] = {"A_shape": a.shape, "B_shape": b.shape, "label_shape": label.shape,
                            "A_dtype": str(a.dtype), "B_dtype": str(b.dtype),
                            "label_dtype": str(label.dtype),
                            "label_values": np.unique(label).astype(int).tolist(),
                            "tile_grid": [h // 1024, w // 1024]}
            for y in range(0, h - 1023, 1024):
                for x in range(0, w - 1023, 1024):
                    candidates.append((split, y, x))
        rng = np.random.default_rng(2026)
        if len(candidates) > 200:
            picks = sorted(rng.choice(len(candidates), size=200, replace=False))
            candidates = [candidates[int(i)] for i in picks]
        for index, (split, y, x) in enumerate(candidates):
            a = gray_tile(arrays[(split, "A")][y:y + 1024, x:x + 1024])
            b = gray_tile(arrays[(split, "B")][y:y + 1024, x:x + 1024])
            label = arrays[(split, "label")][y:y + 1024, x:x + 1024] > 0
            shift = estimate_shift(a, b, label)
            offset, edge_pixels = best_boundary_offset(label, b)
            rows.append({"split": split, "y": y, "x": x, "shift": shift,
                         "o_b": offset, "edge_pixels": edge_pixels})
            if (index + 1) % 20 == 0:
                print(f"WHU {index + 1}/{len(candidates)}", flush=True)
    magnitudes = [float(np.linalg.norm(r["shift"]["ecc"])) for r in rows if r["shift"]["ecc"] is not None]
    offsets = [float(np.linalg.norm(r["o_b"])) for r in rows if r["o_b"] is not None]
    summary = {"source_bytes": args.zip.stat().st_size, "seed": 2026, "audit": audit,
               "sampled_tiles": len(rows), "ecc_n": len(magnitudes), "edge_n": len(offsets),
               "median_shift_px": float(np.median(magnitudes)) if magnitudes else None,
               "fraction_shift_gt2": float(np.mean(np.asarray(magnitudes) > 2)) if magnitudes else None,
               "fraction_shift_gt4": float(np.mean(np.asarray(magnitudes) > 4)) if magnitudes else None,
               "median_o_b_px": float(np.median(offsets)) if offsets else None,
               "interpretation": "descriptive_only"}
    args.output.mkdir(parents=True)
    (args.output / "v9_tiles.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "v9_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
