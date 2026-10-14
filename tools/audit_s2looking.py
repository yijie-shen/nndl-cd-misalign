#!/usr/bin/env python3
"""V8 audit of official S2Looking test pairs and two time-specific labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from label_frame import best_boundary_offset, estimate_shift, gray


KINDS = ("Image1", "Image2", "label", "label1", "label2")


def v8_decision(median_shift, levir_median, o1, o2):
    if median_shift is None or o1 is None or o2 is None:
        return "include_descriptive_only" if levir_median is not None else "pending_v7_levir_median"
    if o1 > 1 or o2 > 1:
        return "include_descriptive_only"
    if levir_median is None:
        return "pending_v7_levir_median"
    return "include_as_real_misalignment_dataset" if median_shift > levir_median else "include_descriptive_only"


def label(path):
    with Image.open(path) as image:
        # Official label1/label2 encode positive pixels as colored RGB, e.g. blue.
        return np.any(np.asarray(image.convert("RGB")) != 0, axis=2).astype(np.uint8) * 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levir-summary", type=Path, help="V7 summary for preregistered V8 decision")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inventories = [{p.name for p in (args.test_root / kind).glob("*.png")} for kind in KINDS]
    if any(names != inventories[0] for names in inventories[1:]):
        raise ValueError("S2Looking test directories have different image IDs")
    if len(inventories[0]) != 1000:
        raise ValueError(f"expected 1000 test pairs, got {len(inventories[0])}")
    rows = []
    value_sets = {kind: set() for kind in KINDS[2:]}
    color_sets = {kind: set() for kind in KINDS[2:]}
    modes = {kind: set() for kind in KINDS[2:]}
    union_mismatches = 0
    for index, name in enumerate(sorted(inventories[0])):
        a = gray(args.test_root / "Image1" / name)
        b = gray(args.test_root / "Image2" / name)
        raw = {kind: label(args.test_root / kind / name) for kind in KINDS[2:]}
        if a.shape != (1024, 1024) or b.shape != a.shape or any(x.shape != a.shape for x in raw.values()):
            raise ValueError(f"wrong dimensions: {name}")
        for kind, image in raw.items():
            with Image.open(args.test_root / kind / name) as source:
                modes[kind].add(source.mode)
                colors = source.convert("RGB").getcolors(maxcolors=32)
                if colors is None:
                    raise ValueError(f"too many annotation colors: {kind}/{name}")
                color_sets[kind].update(tuple(color) for _, color in colors)
            values = set(np.unique(image).tolist())
            value_sets[kind].update(values)
            if not values <= {0, 255}:
                raise ValueError(f"nonbinary {kind}/{name}: {values}")
        if not np.array_equal(raw["label"] > 0, (raw["label1"] > 0) | (raw["label2"] > 0)):
            union_mismatches += 1
        shift = estimate_shift(a, b, raw["label"] > 0)
        o1, n1 = best_boundary_offset(raw["label1"] > 0, b)
        o2, n2 = best_boundary_offset(raw["label2"] > 0, a)
        rows.append({"name": name, "shift": shift, "o_L1_to_I2": o1, "o_L2_to_I1": o2,
                     "edge_pixels_L1": n1, "edge_pixels_L2": n2})
        if (index + 1) % 50 == 0:
            print(f"S2Looking {index + 1}/1000", flush=True)
    magnitudes = np.asarray([np.linalg.norm(r["shift"]["ecc"]) for r in rows if r["shift"]["ecc"] is not None])
    o1 = np.asarray([np.linalg.norm(r["o_L1_to_I2"]) for r in rows if r["o_L1_to_I2"] is not None])
    o2 = np.asarray([np.linalg.norm(r["o_L2_to_I1"]) for r in rows if r["o_L2_to_I1"] is not None])
    audit = {"pairs": len(rows), "size": [1024, 1024],
             "label_values": {kind: sorted(values) for kind, values in value_sets.items()},
             "label_modes": {kind: sorted(values) for kind, values in modes.items()},
             "label_rgb_colors": {kind: sorted(map(list, values)) for kind, values in color_sets.items()},
             "union_mismatch_images": union_mismatches,
             "ecc_n": len(magnitudes), "median_shift_px": float(np.median(magnitudes)) if len(magnitudes) else None,
             "edge_n_L1": len(o1), "edge_n_L2": len(o2),
             "median_o_L1_to_I2": float(np.median(o1)) if len(o1) else None,
             "median_o_L2_to_I1": float(np.median(o2)) if len(o2) else None,
             "official_repo_commit": "6a0e4b0e9cc0057a913132fa2963a192755259d6",
             "license_in_official_repo": "not_declared"}
    if args.levir_summary:
        levir = json.loads(args.levir_summary.read_text())
        levir_median = levir["splits"]["test"]["median_shift_px"]
        audit["levir_test_median_shift_px"] = levir_median
    else:
        levir_median = None
    audit["preregistered_decision"] = v8_decision(
        audit["median_shift_px"], levir_median,
        audit["median_o_L1_to_I2"], audit["median_o_L2_to_I1"])
    args.output.mkdir(parents=True)
    (args.output / "v8_pairs.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "v8_summary.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
