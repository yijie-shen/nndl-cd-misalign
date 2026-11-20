#!/usr/bin/env python3
"""L3 follow-up: why is ORB inaccurate on LEVIR? Match / RANSAC-inlier statistics for the same ORB+RANSAC settings.

Compares (a) same-date registration (A' = shifted A against A itself) with (b) cross-date registration (A' against B)
on the test originals at one translation level. Reports matches, RANSAC inliers, inlier ratio and 3x3-grid error.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import register_a_to_b as reg
from make_perturb import image_parameters, transform


def orb_stats(a_pert, valid, target):
    gray_a, gray_b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a_pert, target))
    mask = cv2.erode((valid > 0).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))   # as register_orb
    orb = cv2.ORB_create(nfeatures=5000)
    key_a, desc_a = orb.detectAndCompute(gray_a, mask)
    key_b, desc_b = orb.detectAndCompute(gray_b, None)
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc_a, desc_b)
    src = np.float32([key_a[m.queryIdx].pt for m in matches])
    dst = np.float32([key_b[m.trainIdx].pt for m in matches])
    warp, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    return len(matches), (int(inliers.sum()) if inliers is not None else 0), warp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="levir_1024/test")
    parser.add_argument("--level", default="T8")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = {"level": args.level, "same_date": [], "cross_date": []}
    for name in sorted(p.name for p in (args.data / "A").glob("*.png")):
        a = np.asarray(Image.open(args.data / "A" / name).convert("RGB"))
        b = np.asarray(Image.open(args.data / "B" / name).convert("RGB"))
        pert, valid, meta = transform(a, args.level, image_parameters(name))
        for key, target in (("same_date", a), ("cross_date", b)):
            matches, inliers, warp = orb_stats(pert, valid, target)
            out[key].append({"name": name, "matches": matches, "inliers": inliers,
                             "ratio": inliers / matches if matches else 0.0,
                             "error_px": reg.geometric_error(meta, warp, a.shape[:2]) if warp is not None else None})
    summary = {}
    for key in ("same_date", "cross_date"):
        rows = out[key]
        err = np.array([r["error_px"] for r in rows if r["error_px"] is not None])
        summary[key] = {"images": len(rows), "median_matches": float(np.median([r["matches"] for r in rows])),
                        "median_inliers": float(np.median([r["inliers"] for r in rows])),
                        "median_ratio": float(np.median([r["ratio"] for r in rows])),
                        "fraction_inliers_below_20": float(np.mean([r["inliers"] < 20 for r in rows])),
                        "error_median": float(np.median(err)), "error_p90": float(np.quantile(err, .9)),
                        "fraction_error_over_2px": float(np.mean(err > 2))}
    out["summary"] = summary
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
