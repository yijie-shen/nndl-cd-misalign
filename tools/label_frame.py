#!/usr/bin/env python3
"""V7 frame audit: A-to-B shift, label-edge offset, and preregistered decision."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


OFFSETS = range(-10, 11)


def gray(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255


def binary_label(path):
    with Image.open(path) as image:
        values = np.asarray(image.convert("L"))
    return values == 255


def estimate_shift(a, b, label):
    """Return independent A→B displacement estimates in (dx,dy) order."""
    if a.shape != b.shape or a.shape != label.shape:
        raise ValueError("A/B/label shapes differ")
    if np.array_equal(a, b):
        return {"ecc": [0.0, 0.0], "phase": [0.0, 0.0], "phase_response": 1.0,
                "disagreement": 0.0, "reliable": True}
    h, w = a.shape
    unchanged = (cv2.dilate(label.astype(np.uint8), np.ones((31, 31), np.uint8)) == 0).astype(np.uint8)
    warp = np.eye(2, 3, dtype=np.float32)
    previous = 1.0
    ecc_ok = True
    try:
        for scale in (0.25, 0.5, 1.0):
            shape = (round(w * scale), round(h * scale))
            aa = cv2.resize(a, shape, interpolation=cv2.INTER_AREA)
            bb = cv2.resize(b, shape, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(unchanged, shape, interpolation=cv2.INTER_NEAREST)
            warp[:, 2] *= scale / previous
            _, warp = cv2.findTransformECC(aa, bb, warp, cv2.MOTION_TRANSLATION,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), mask, 5)
            previous = scale
    except cv2.error:
        ecc_ok = False
    pc, response = cv2.phaseCorrelate(a.astype(np.float64), b.astype(np.float64),
                                     cv2.createHanningWindow((w, h), cv2.CV_64F))
    ecc = [float(warp[0, 2]), float(warp[1, 2])] if ecc_ok else None
    phase = [float(pc[0]), float(pc[1])]
    disagreement = float(np.linalg.norm(np.asarray(ecc) - phase)) if ecc_ok else None
    return {"ecc": ecc, "phase": phase, "phase_response": float(response),
            "disagreement": disagreement, "reliable": bool(ecc_ok and disagreement <= 2)}


def best_boundary_offset(label, b):
    """Search preregistered integer offsets by mean Sobel magnitude on label edges."""
    boundary = cv2.morphologyEx(label.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(boundary)
    if len(xs) < 2000:
        return None, len(xs)
    smooth = cv2.GaussianBlur(b, (0, 0), 1)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    h, w = b.shape
    # Fix the sampled boundary set so every offset has the same denominator.
    inside = (xs >= 10) & (xs < w - 10) & (ys >= 10) & (ys < h - 10)
    xs, ys = xs[inside], ys[inside]
    if not len(xs):
        return None, int(len(xs))
    best = (-np.inf, 0, 0)
    for dy in OFFSETS:
        for dx in OFFSETS:
            score = float(gradient[ys + dy, xs + dx].mean())
            if score > best[0]:
                best = (score, dx, dy)
    return [best[1], best[2]], int(len(xs))


def classify(shift, offset):
    if offset is None or not shift["reliable"] or np.linalg.norm(shift["ecc"]) < 2:
        return None
    o = np.asarray(offset)
    s = np.asarray(shift["ecc"])
    return "B" if np.linalg.norm(o) < np.linalg.norm(o - s) else "A"


def decision(rows):
    included = [r for r in rows if r["classification"] in ("A", "B")]
    if not included:
        return {"decision": "mixed_or_indeterminate", "included": 0}
    b_fraction = sum(r["classification"] == "B" for r in included) / len(included)
    o = np.asarray([r["o_b"] for r in included], float)
    s = np.asarray([r["shift"]["ecc"] for r in included], float)
    median_b = float(np.median(np.linalg.norm(o, axis=1)))
    median_a = float(np.median(np.linalg.norm(o - s, axis=1)))
    if b_fraction >= .7 and median_b <= 1:
        verdict = "B_frame"
    elif 1 - b_fraction >= .7 and median_a <= 1:
        verdict = "A_frame"
    else:
        verdict = "mixed_or_indeterminate"
    return {"decision": verdict, "included": len(included), "B_fraction": b_fraction,
            "median_o_b": median_b, "median_o_b_minus_s": median_a}


def process_image(a_path, b_path, label_path):
    a, b, label = gray(a_path), gray(b_path), binary_label(label_path)
    shift = estimate_shift(a, b, label)
    offset, boundary_pixels = best_boundary_offset(label, b)
    return {"name": a_path.name, "shift": shift, "o_b": offset,
            "boundary_pixels": boundary_pixels, "classification": classify(shift, offset)}


def positive_controls(test_root, perturb_root, params_root):
    rows = {condition: [] for condition in ("T2", "T4", "T8")}
    for a_path in sorted((test_root / "A").glob("*.png")):
        name = a_path.name
        label = binary_label(test_root / "label" / name)
        o_b, _ = best_boundary_offset(label, gray(test_root / "B" / name))
        if o_b is None:
            continue
        for condition in rows:
            b_path = perturb_root / condition / "B" / name
            meta = json.loads((params_root / condition / f"{a_path.stem}.json").read_text())
            o_bp, _ = best_boundary_offset(label, gray(b_path))
            if o_bp is None:
                continue
            t = np.asarray([meta["dx"], meta["dy"]], float)
            error = float(np.linalg.norm(np.asarray(o_bp) - o_b - t))
            rows[condition].append({"name": name, "o_b": o_b, "o_b_prime": o_bp,
                                    "known_t": t.tolist(), "error_px": error})
    summary = {condition: {"n": len(values),
                           "median_error_px": float(np.median([r["error_px"] for r in values])) if values else None,
                           "passed": bool(values and np.median([r["error_px"] for r in values]) <= 1)}
               for condition, values in rows.items()}
    return rows, summary, all(item["passed"] for item in summary.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True, help="levir_1024 with train/val/test")
    parser.add_argument("--perturb-root", type=Path, required=True, help="V3 B-prime conditions")
    parser.add_argument("--params-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positive-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    positive, controls, passed = positive_controls(args.data_root / "test", args.perturb_root, args.params_root)
    args.output.mkdir(parents=True)
    (args.output / "positive_controls.json").write_text(json.dumps({"rows": positive, "summary": controls}, indent=2) + "\n")
    if not passed:
        raise RuntimeError(f"V7 positive control failed; no frame decision: {controls}")
    if args.positive_only:
        print(json.dumps(controls, indent=2))
        return
    rows = []
    by_split = {}
    positive_by_name = {condition: {r["name"]: r for r in values}
                        for condition, values in positive.items()}
    for split in ("train", "val", "test"):
        split_rows = []
        root = args.data_root / split
        for a_path in sorted((root / "A").glob("*.png")):
            row = process_image(a_path, root / "B" / a_path.name, root / "label" / a_path.name)
            row["split"] = split
            row["o_b_prime"] = {condition: positive_by_name[condition][a_path.name]["o_b_prime"]
                                 for condition in positive if a_path.name in positive_by_name[condition]} if split == "test" else {}
            split_rows.append(row)
        if not split_rows:
            raise ValueError(f"empty split: {split}")
        shifts = np.asarray([r["shift"]["ecc"] for r in split_rows if r["shift"]["ecc"] is not None])
        magnitude = np.linalg.norm(shifts, axis=1)
        by_split[split] = {"n": len(split_rows), "ecc_n": len(shifts),
                           "median_shift_px": float(np.median(magnitude)),
                           "fraction_gt2": float(np.mean(magnitude > 2)),
                           "fraction_gt4": float(np.mean(magnitude > 4)),
                           "edge_skipped": sum(r["o_b"] is None for r in split_rows)}
        rows.extend(split_rows)
    summary = {"positive_controls": controls, "splits": by_split, "frame": decision(rows)}
    (args.output / "v7_label_frame.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "v7_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for split in ("train", "val", "test"):
        values = [np.linalg.norm(r["shift"]["ecc"]) for r in rows
                  if r["split"] == split and r["shift"]["ecc"] is not None]
        ax.hist(values, bins=np.arange(0, 21), alpha=.45, label=split)
    ax.set(xlabel="Original A-to-B displacement (px)", ylabel="Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "v7_shift_histogram.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
