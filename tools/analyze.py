#!/usr/bin/env python3
"""Offline paired bootstrap, error breakdown and robustness plots."""
import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from make_perturb import CONDITIONS


def f1(cm):
    tp = cm[..., 1, 1]
    return np.divide(2 * tp, 2 * tp + cm[..., 0, 1] + cm[..., 1, 0],
                     out=np.zeros_like(tp, dtype=float), where=(2 * tp + cm[..., 0, 1] + cm[..., 1, 0]) != 0)


def load_cm(path):
    with np.load(path) as data:
        names = data["names"].astype(str)
        originals = data["originals"].astype(str)
        cm = data["cm"].astype(np.int64)
    return names, originals, cm


def max_displacement(condition):
    value = float(condition[1:])
    corner_radius = math.hypot(1023 / 2, 1023 / 2)
    if condition.startswith("R"):
        return 2 * corner_radius * math.sin(math.radians(value) / 2)
    if condition.startswith("S"):
        return abs(value - 1) * corner_radius
    return value


def assemble(pred_dir, original_name):
    canvas = np.zeros((1024, 1024), np.uint8)
    stem = Path(original_name).stem
    for row in range(4):
        for col in range(4):
            with Image.open(pred_dir / f"{stem}_{row}_{col}.png") as image:
                canvas[row * 256:(row + 1) * 256, col * 256:(col + 1) * 256] = np.asarray(image.convert("L")) > 0
    return canvas.astype(bool)


def error_breakdown(results, label_dir, valid_dir, original_names, prefix="v3_", label_for=None):
    """label_for(condition, name) -> bool ground truth in the scored frame (P3: warped label); default: label_dir."""
    details = {}
    clean_dir = results / f"{prefix}clean" / "pred"
    for condition in CONDITIONS:
        radius = max_displacement(condition) + 2 if condition != "clean" else 0
        counts = {"new_fp_near_gt": 0, "new_fp_far_gt": 0,
                  "new_fn_near_boundary": 0, "new_fn_interior": 0,
                  "small_detected": 0, "small_total": 0,
                  "medium_detected": 0, "medium_total": 0,
                  "large_detected": 0, "large_total": 0}
        # Component areas are computed once per image, then grouped globally below.
        components = []
        for name in original_names:
            if label_for is None:
                with Image.open(label_dir / name) as image:
                    gt = np.asarray(image) == 255
            else:
                gt = label_for(condition, name)
            with Image.open(valid_dir / name) as image:
                valid = np.asarray(image) > 0
            clean = assemble(clean_dir, name)
            pred = assemble(results / f"{prefix}{condition}" / "pred", name)
            new_fp = valid & ~gt & pred & ~clean
            new_fn = valid & gt & ~pred & clean
            near_gt = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 3) <= radius
            near_boundary = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 3) <= radius
            counts["new_fp_near_gt"] += int(np.count_nonzero(new_fp & near_gt))
            counts["new_fp_far_gt"] += int(np.count_nonzero(new_fp & ~near_gt))
            counts["new_fn_near_boundary"] += int(np.count_nonzero(new_fn & near_boundary))
            counts["new_fn_interior"] += int(np.count_nonzero(new_fn & ~near_boundary))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
            for component in range(1, n):
                pixels = labels == component
                eligible = pixels & valid
                area = int(np.count_nonzero(eligible))
                if area:
                    components.append((area, np.count_nonzero(pred & eligible) >= .5 * area))
        if components:
            areas = np.array([item[0] for item in components])
            q1, q2 = np.quantile(areas, [1 / 3, 2 / 3])
            for area, detected in components:
                size = "small" if area <= q1 else "medium" if area <= q2 else "large"
                counts[f"{size}_total"] += 1
                counts[f"{size}_detected"] += int(detected)
        details[condition] = counts
    return details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True, help="root with v3_<condition> dirs")
    parser.add_argument("--labels", type=Path, required=True, help="levir_1024/test/label")
    parser.add_argument("--valid", type=Path, required=True, help="perturb_1024/valid_common")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--skip-pixel-breakdown", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    loaded = {cond: load_cm(args.results / f"v3_{cond}" / "cm_per_image.npz") for cond in CONDITIONS}
    names, originals, _ = loaded["clean"]
    unique = np.unique(originals)
    if len(unique) != 128 or len(names) != 2048:
        raise ValueError("expected 128 originals and 2048 tiles")
    per_origin = {}
    for condition, (cond_names, cond_originals, cm) in loaded.items():
        if not np.array_equal(names, cond_names) or not np.array_equal(originals, cond_originals):
            raise ValueError(f"tile order differs for {condition}")
        per_origin[condition] = np.stack([cm[originals == name].sum(axis=0) for name in unique])
    rng = np.random.default_rng(2026)
    draw = rng.integers(0, len(unique), size=(args.bootstrap, len(unique)))
    clean_samples = f1(per_origin["clean"][draw].sum(axis=1)) * 100
    clean_point = float(f1(per_origin["clean"].sum(axis=0)) * 100)
    summary = {"seed": 2026, "bootstrap_clusters": 128, "bootstrap_draws": args.bootstrap,
               "clean_f1_points": clean_point, "conditions": {}}
    for condition in CONDITIONS:
        cms = per_origin[condition]
        samples = f1(cms[draw].sum(axis=1)) * 100
        point = float(f1(cms.sum(axis=0)) * 100)
        delta = point - clean_point
        ci = np.quantile(samples - clean_samples, [.025, .975]).tolist()
        summary["conditions"][condition] = {"f1_points": point, "f1_ci95": np.quantile(samples, [.025, .975]).tolist(),
                                             "delta_f1_points": delta, "delta_ci95": ci}
    summary["translation_mean_f1_points"] = float(np.mean([summary["conditions"][f"T{d}"]["f1_points"] for d in (1, 2, 4, 8, 16)]))
    positions = [0, 1, 2, 4, 8, 16]
    deltas = [0] + [summary["conditions"][f"T{d}"]["delta_f1_points"] for d in positions[1:]]
    crossing = None
    for i in range(1, len(positions)):
        if deltas[i] <= -5 < deltas[i - 1]:
            crossing = positions[i - 1] + (positions[i] - positions[i - 1]) * (-5 - deltas[i - 1]) / (deltas[i] - deltas[i - 1])
            break
    summary["translation_pixels_for_minus_5_points"] = crossing
    d4 = summary["conditions"]["T4"]
    d8 = summary["conditions"]["T8"]
    significant4 = d4["delta_ci95"][0] * d4["delta_ci95"][1] > 0
    significant8 = d8["delta_ci95"][0] * d8["delta_ci95"][1] > 0
    if d4["delta_f1_points"] <= -5 and significant4:
        decision = "strong_failure"
    elif -5 <= d8["delta_f1_points"] <= -2 and significant8:
        decision = "weak_failure"
    elif d8["delta_f1_points"] > -2 or not significant8:
        decision = "no_clear_failure"
    else:
        decision = "not_covered_by_preregistered_table"
    summary["preregistered_v3_decision"] = decision
    if not args.skip_pixel_breakdown:
        summary["pixel_breakdown"] = error_breakdown(args.results, args.labels, args.valid, unique)
    args.output.mkdir(parents=True)
    (args.output / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, (prefix, xs, unit) in zip(axes.flat, [("T", [1, 2, 4, 8, 16], "translation pixels"),
                                                   ("R", [.5, 1, 2], "rotation degrees"),
                                                   ("S", [1.01, 1.02], "scale"),
                                                   ("L", [2, 4, 8], "local max pixels")]):
        ys = [summary["conditions"][f"{prefix}{x}"]["f1_points"] for x in xs]
        ax.plot(xs, ys, marker="o")
        ax.axhline(clean_point, color="gray", linestyle="--", linewidth=1)
        ax.set(xlabel=unit, ylabel="Change-class F1 (points)")
    fig.tight_layout()
    fig.savefig(args.output / "robustness.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"decision": decision, "clean_f1_points": clean_point, "T4": d4, "T8": d8}, indent=2))


if __name__ == "__main__":
    main()
