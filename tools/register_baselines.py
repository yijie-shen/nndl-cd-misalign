#!/usr/bin/env python3
"""Register perturbed B to A with ECC, ORB or the known oracle transform."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from make_perturb import CONDITIONS


METHODS = {"ecc_translation": cv2.MOTION_TRANSLATION,
           "ecc_euclidean": cv2.MOTION_EUCLIDEAN,
           "ecc_affine": cv2.MOTION_AFFINE}


def affine_points(matrix, points):
    return points @ matrix[:, :2].T + matrix[:, 2]


def local_field(meta, shape):
    grid = np.asarray(meta["control_grid"], dtype=np.float32)
    field = cv2.resize(grid, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    field *= meta["max_displacement"] / np.max(np.linalg.norm(field, axis=2))
    return field


def oracle(image, valid, meta):
    h, w = image.shape[:2]
    if meta["kind"] == "local":
        field = local_field(meta, (h, w))
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x, y = xx.copy(), yy.copy()
        for _ in range(6):
            displacement = cv2.remap(field, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            x, y = xx + displacement[:, :, 0], yy + displacement[:, :, 1]
        aligned = cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask = cv2.remap(valid, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return aligned, cv2.erode(mask, np.ones((3, 3), np.uint8)), None
    matrix = cv2.invertAffineTransform(np.asarray(meta["matrix"], dtype=np.float64))
    aligned = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(valid, matrix, (w, h), flags=cv2.INTER_NEAREST)
    return aligned, cv2.erode(mask, np.ones((3, 3), np.uint8)), matrix


def register(a, b, valid, method):
    h, w = a.shape[:2]
    gray_a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    if method in METHODS:
        warp = np.eye(2, 3, dtype=np.float32)
        score = None
        previous_scale = 1
        for scale in (.25, .5, 1):
            size = (round(w * scale), round(h * scale))
            template = cv2.resize(gray_a, size, interpolation=cv2.INTER_AREA)
            moving = cv2.resize(gray_b, size, interpolation=cv2.INTER_AREA)
            warp[:, 2] *= scale / previous_scale
            score, warp = cv2.findTransformECC(template.astype(np.float32) / 255,
                                               moving.astype(np.float32) / 255,
                                               warp, METHODS[method],
                                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6),
                                               None, 5)
            previous_scale = scale
        flags = cv2.WARP_INVERSE_MAP
        effective = cv2.invertAffineTransform(warp)
    else:
        orb = cv2.ORB_create(nfeatures=5000)
        key_a, descriptors_a = orb.detectAndCompute(gray_a, None)
        key_b, descriptors_b = orb.detectAndCompute(gray_b, None)
        if descriptors_a is None or descriptors_b is None:
            raise ValueError("ORB found no descriptors")
        matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(descriptors_b, descriptors_a)
        if len(matches) < 3:
            raise ValueError("ORB found fewer than three matches")
        src = np.float32([key_b[m.queryIdx].pt for m in matches])
        dst = np.float32([key_a[m.trainIdx].pt for m in matches])
        warp, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
        if warp is None or inliers.sum() < 3:
            raise ValueError("ORB RANSAC failed")
        score, flags, effective = float(inliers.mean()), 0, warp
    aligned = cv2.warpAffine(b, warp, (w, h), flags=cv2.INTER_LINEAR | flags)
    mask = cv2.warpAffine(valid, warp, (w, h), flags=cv2.INTER_NEAREST | flags)
    return aligned, cv2.erode(mask, np.ones((3, 3), np.uint8)), effective, float(score)


def geometric_error(meta, effective, shape):
    if effective is None:
        return 0.0
    h, w = shape
    coords = np.array([[w * x, h * y] for y in (.25, .5, .75) for x in (.25, .5, .75)], dtype=np.float32)
    if meta["kind"] == "local":
        field = local_field(meta, shape)
        points = coords.copy()
        for _ in range(6):
            sampled = cv2.remap(field, points[:, 0].reshape(1, -1), points[:, 1].reshape(1, -1), cv2.INTER_LINEAR)[0]
            points = coords + sampled
    else:
        points = affine_points(np.asarray(meta["matrix"]), coords)
    return float(np.linalg.norm(affine_points(effective, points) - coords, axis=1).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-dir", type=Path, required=True)
    parser.add_argument("--perturb", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--common-valid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="local smoke test only")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS[1:], default=CONDITIONS[1:])
    parser.add_argument("--methods", nargs="+", choices=list(METHODS) + ["orb", "oracle"], default=list(METHODS) + ["orb", "oracle"])
    args = parser.parse_args()
    if args.output.exists() or args.log.exists():
        raise FileExistsError("registration output or log already exists")
    names = sorted(p.name for p in args.a_dir.glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    elif len(names) != 128:
        raise ValueError(f"expected 128 test originals, got {len(names)}")
    methods = args.methods
    args.output.mkdir(parents=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", "method", "name", "seconds_cpu", "converged", "mean_error_px", "failure", "score", "message"])
        writer.writeheader()
        for condition in args.conditions:
            for method in methods:
                for kind in ("B", "valid"):
                    (args.output / method / condition / kind).mkdir(parents=True, exist_ok=True)
            for name in names:
                with Image.open(args.a_dir / name) as image:
                    a = np.asarray(image.convert("RGB"))
                with Image.open(args.perturb / condition / "B" / name) as image:
                    b = np.asarray(image.convert("RGB"))
                with Image.open(args.perturb / condition / "valid" / name) as image:
                    valid = np.asarray(image.convert("L"))
                with Image.open(args.common_valid / name) as image:
                    common = np.asarray(image.convert("L"))
                meta = json.loads((args.params / condition / f"{Path(name).stem}.json").read_text())
                for method in methods:
                    started = time.process_time()
                    converged, score, message = True, None, ""
                    try:
                        if method == "oracle":
                            aligned, mask, effective = oracle(b, valid, meta)
                        else:
                            aligned, mask, effective, score = register(a, b, valid, method)
                        error = geometric_error(meta, effective, a.shape[:2])
                    except (cv2.error, ValueError) as exc:
                        converged, aligned, mask, error, message = False, b, valid, None, str(exc)
                    seconds = time.process_time() - started
                    mask = cv2.bitwise_and(mask, common)
                    target = args.output / method / condition
                    Image.fromarray(aligned).save(target / "B" / name)
                    Image.fromarray(mask).save(target / "valid" / name)
                    writer.writerow({"condition": condition, "method": method, "name": name,
                                     "seconds_cpu": seconds, "converged": int(converged),
                                     "mean_error_px": error, "failure": int(not converged or error is not None and error > 2),
                                     "score": score, "message": message})
            stream.flush()
            print(f"{condition}: {len(names)} originals × {len(methods)} methods", flush=True)


if __name__ == "__main__":
    main()
