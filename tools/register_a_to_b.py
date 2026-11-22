#!/usr/bin/env python3
"""F4: register the perturbed A' onto the unperturbed B (P2 reference frame).

Direction note: `register_baselines.py` registers perturbed B' onto A (P1 frame). Here
the moving image is A' and the target frame is B, so the estimated warp W maps
A'-coordinates to B-coordinates and the aligned image is A'(W^-1(x)) in the B frame.

Methods (fixed by 03_阶段任务与验收.md, "F4 代码规格"):
  ecc     multi-scale ECC (scales 0.25, 0.5, 1); model chosen by perturbation family:
          T and L -> translation, R -> Euclidean, S -> affine. Only pixels outside the
          label dilated by a 31x31 kernel (the unchanged area) contribute to the ECC.
  orb     ORB (5000 features) + RANSAC partial affine.
  oracle  exact inverse of the known perturbation (upper bound, not a method).

Implementation choices not spelled out by the spec (no parameter was tuned on test):
  * ECC template = A' (pixels outside A' validity filled with the mean of the valid gray
    values to avoid a zero border edge), ECC input = B with the unchanged-area mask given
    in the B frame (OpenCV applies `inputMask` to the input image).
  * ECC termination: 100 iterations, eps 1e-6, Gaussian filter 5 (same as register_baselines).
  * ORB keypoints in A' are restricted to the eroded A' valid area; RANSAC threshold 3 px.
  * Output valid area = warped A' valid area (nearest, eroded 3x3) AND common valid area.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from make_perturb import CONDITIONS
from register_baselines import affine_points, local_field, oracle

SCALES = (0.25, 0.5, 1.0)
ECC_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
FAMILY_MODEL = {"T": cv2.MOTION_TRANSLATION, "L": cv2.MOTION_TRANSLATION,
                "R": cv2.MOTION_EUCLIDEAN, "S": cv2.MOTION_AFFINE}
METHODS = ("ecc", "orb", "oracle")
REJECT_LIMIT_PX = 32.0  # addendum 2: same bound as the teammate's phase-correlation acceptance rule


def ecc_motion(condition):
    """Motion model by perturbation family (first letter of the condition name)."""
    return FAMILY_MODEL[condition[0]]


def unchanged_mask(label, size=31, label_free=False):
    """255 where the label dilated by size x size is zero (the unchanged area).

    label_free=True (exploratory, not the registered setting): every pixel counts, no label is used."""
    if label_free:
        return np.full(np.shape(label)[:2], 255, np.uint8)
    changed = cv2.dilate((np.asarray(label) > 0).astype(np.uint8), np.ones((size, size), np.uint8))
    return np.where(changed > 0, 0, 255).astype(np.uint8)


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def register_ecc(a_pert, a_valid, b, mask_b, motion):
    """Multi-scale ECC. Returns (2x3 float64 warp A'->B, ECC correlation at full scale)."""
    h, w = a_pert.shape[:2]
    gray_a, gray_b = _gray(a_pert), _gray(b)
    inside = a_valid > 0
    fill = gray_a[inside].mean() if inside.any() else 128
    gray_a = np.where(inside, gray_a, np.uint8(round(fill)))
    warp = np.eye(2, 3, dtype=np.float32)
    previous, score = 1.0, 0.0
    for scale in SCALES:
        size = (round(w * scale), round(h * scale))
        template = cv2.resize(gray_a, size, interpolation=cv2.INTER_AREA)
        target = cv2.resize(gray_b, size, interpolation=cv2.INTER_AREA)
        mask = (cv2.resize(mask_b, size, interpolation=cv2.INTER_AREA) == 255).astype(np.uint8) * 255
        warp[:, 2] *= scale / previous
        score, warp = cv2.findTransformECC(template.astype(np.float32) / 255,
                                           target.astype(np.float32) / 255,
                                           warp, motion, ECC_CRITERIA, mask, 5)
        previous = scale
    return warp.astype(np.float64), float(score)


def register_orb(a_pert, a_valid, b):
    """ORB (5000) + RANSAC partial affine. Returns (2x3 float64 warp A'->B, inlier ratio)."""
    gray_a, gray_b = _gray(a_pert), _gray(b)
    keypoint_mask = cv2.erode((a_valid > 0).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
    orb = cv2.ORB_create(nfeatures=5000)
    key_a, desc_a = orb.detectAndCompute(gray_a, keypoint_mask)
    key_b, desc_b = orb.detectAndCompute(gray_b, None)
    if desc_a is None or desc_b is None:
        raise ValueError("ORB found no descriptors")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc_a, desc_b)
    if len(matches) < 3:
        raise ValueError("ORB found fewer than three matches")
    src = np.float32([key_a[m.queryIdx].pt for m in matches])
    dst = np.float32([key_b[m.trainIdx].pt for m in matches])
    warp, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if warp is None or inliers.sum() < 3:
        raise ValueError("ORB RANSAC failed")
    return warp.astype(np.float64), float(inliers.mean())


def apply_registration(a_pert, a_valid, warp, common_valid):
    """Aligned A in the B frame and its valid area (= warped validity AND common valid)."""
    h, w = a_pert.shape[:2]
    if warp is None:
        aligned, valid = a_pert, a_valid
    else:
        aligned = cv2.warpAffine(a_pert, warp, (w, h), flags=cv2.INTER_LINEAR)
        valid = cv2.warpAffine(a_valid, warp, (w, h), flags=cv2.INTER_NEAREST)
        valid = cv2.erode(valid, np.ones((3, 3), np.uint8))
    return aligned, cv2.bitwise_and(valid, common_valid)


GRID_3X3 = [(x, y) for y in (.25, .5, .75) for x in (.25, .5, .75)]
CORNERS_CENTER = [(0, 0), (1, 0), (0, 1), (1, 1), (.5, .5)]


def known_points(meta, shape, fractions=GRID_3X3):
    """Positions of reference points (fractions of width/height; default 3x3 grid) inside A'."""
    h, w = shape
    coords = np.array([[(w - 1) * x, (h - 1) * y] for x, y in fractions], dtype=np.float32)
    if meta["kind"] == "local":
        field = local_field(meta, shape)
        points = coords.copy()
        for _ in range(6):
            sampled = cv2.remap(field, points[:, 0].reshape(1, -1), points[:, 1].reshape(1, -1), cv2.INTER_LINEAR)[0]
            points = coords + sampled
        return coords, points
    return coords, affine_points(np.asarray(meta["matrix"]), coords)


def corner_center_error(meta, warp, shape):
    """Mean position error (px) over the four image corners and the centre."""
    return geometric_error(meta, warp, shape, CORNERS_CENTER)


def geometric_error(meta, warp, shape, fractions=GRID_3X3, target_offset=(0.0, 0.0)):
    """Mean distance (px) between W(A' position) and the true B position over reference points.

    target_offset moves the target: with the V7 native A->B displacement it gives the native-adjusted error,
    i.e. the ideal registration of A' onto B maps the A' point of A-content at c to c + V7."""
    coords, points = known_points(meta, shape, fractions)
    identity = np.eye(2, 3)
    target = coords + np.asarray(target_offset, np.float32)
    return float(np.linalg.norm(affine_points(identity if warp is None else warp, points) - target, axis=1).mean())


def center_error(meta, warp, shape):
    """Distance (px) between the estimated and the true B position of the image centre."""
    coords, points = known_points(meta, shape)
    return float(np.linalg.norm(affine_points(np.eye(2, 3) if warp is None else warp, points[4:5])[0] - coords[4]))


def mean_corner_center_displacement(warp, shape):
    """Mean |W(p) - p| over the four image corners and the centre (px)."""
    h, w = shape
    points = np.array([[(w - 1) * x, (h - 1) * y] for x, y in CORNERS_CENTER], dtype=np.float64)
    return float(np.linalg.norm(affine_points(warp, points) - points, axis=1).mean())


def rejects(warp, shape, limit=REJECT_LIMIT_PX):
    """Rejection rule (addendum 2): no estimate (non-convergence/failure) or mean displacement above `limit` px.
    Uses only the estimate, never the known displacement."""
    return warp is None or mean_corner_center_displacement(warp, shape) > limit


def run_method(method, condition, a_pert, a_valid, b, label, meta, label_free=False):
    """Return (warp or None, score, message). Never raises on estimator failure.
    label_free: ECC without the label-based exclusion mask (exploratory option; default off = registered setting)."""
    try:
        if method == "ecc":
            warp, score = register_ecc(a_pert, a_valid, b, unchanged_mask(label, label_free=label_free), ecc_motion(condition))
            return warp, score, ""
        warp, score = register_orb(a_pert, a_valid, b)
        return warp, score, ""
    except (cv2.error, ValueError) as exc:
        return None, None, str(exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b-dir", type=Path, required=True, help="levir_1024/test/B (unperturbed reference)")
    parser.add_argument("--label-dir", type=Path, required=True, help="levir_1024/test/label")
    parser.add_argument("--perturb", type=Path, required=True,
                        help="perturb_p2 root: <condition>/B holds the perturbed A images (make_perturb naming)")
    parser.add_argument("--params", type=Path, required=True, help="params_p2")
    parser.add_argument("--common-valid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="local smoke test only")
    parser.add_argument("--v7", type=Path,
                        help="v7_label_frame.json: adds the native-adjusted error/failure columns (addendum 2)")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS[1:], default=CONDITIONS[1:])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["ecc", "orb"])
    parser.add_argument("--label-free-mask", action="store_true",
                        help="EXPLORATORY: ECC without the label-based exclusion mask (all valid pixels count). Default off")
    parser.add_argument("--reject-rule", action="store_true",
                        help=f"sensitivity version (addendum 2): drop registrations whose mean corner/centre "
                             f"displacement exceeds {REJECT_LIMIT_PX:g} px or that failed; feed A' unchanged. Default off")
    args = parser.parse_args()
    if args.output.exists() or args.log.exists():
        raise FileExistsError("registration output or log already exists")
    names = sorted(p.name for p in args.b_dir.glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    elif len(names) != 128:
        raise ValueError(f"expected 128 test originals, got {len(names)}")
    args.output.mkdir(parents=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    fields = ["condition", "method", "name", "seconds_cpu", "converged", "known_shift_px",
              "mean_error_px", "center_error_px", "failure", "score", "message", "rejected",
              "mean_error_native_px", "failure_native"]
    native = {}
    if args.v7:
        native = {r["name"]: r["shift"]["ecc"] for r in json.loads(args.v7.read_text())
                  if r.get("split") == "test" and r.get("shift") and r["shift"].get("ecc") is not None}
    with args.log.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for condition in args.conditions:
            for method in args.methods:
                for kind in ("A", "valid"):
                    (args.output / method / condition / kind).mkdir(parents=True, exist_ok=True)
            for name in names:
                def load(path, mode):
                    with Image.open(path) as image:
                        return np.asarray(image.convert(mode)).copy()
                b = load(args.b_dir / name, "RGB")
                label = load(args.label_dir / name, "L")
                a_pert = load(args.perturb / condition / "B" / name, "RGB")
                a_valid = load(args.perturb / condition / "valid" / name, "L")
                common = load(args.common_valid / name, "L")
                meta = json.loads((args.params / condition / f"{Path(name).stem}.json").read_text())
                for method in args.methods:
                    started = time.process_time()
                    if method == "oracle":
                        aligned, mask, _ = oracle(a_pert, a_valid, meta)
                        warp, score, message, rejected = None, None, "", False
                        mask, converged, error, centre = cv2.bitwise_and(mask, common), True, 0.0, 0.0
                        error_native = float(np.hypot(*native[name])) if name in native else None
                        seconds = time.process_time() - started
                    else:
                        warp, score, message = run_method(method, condition, a_pert, a_valid, b, label, meta, args.label_free_mask)
                        seconds = time.process_time() - started
                        converged = warp is not None
                        rejected = bool(args.reject_rule and rejects(warp, b.shape[:2]))
                        if rejected:
                            warp = None
                        aligned, mask = apply_registration(a_pert, a_valid, warp, common)
                        measured = warp is not None or rejected   # a rejected estimate leaves A' unregistered
                        error = geometric_error(meta, warp, b.shape[:2]) if measured else None
                        centre = center_error(meta, warp, b.shape[:2]) if measured else None
                        error_native = (geometric_error(meta, warp, b.shape[:2], target_offset=native[name])
                                        if measured and name in native else None)
                    known = meta.get("pixels", meta.get("max_displacement", 0.0))
                    target = args.output / method / condition
                    Image.fromarray(aligned).save(target / "A" / name)
                    Image.fromarray(mask).save(target / "valid" / name)
                    writer.writerow({"condition": condition, "method": method, "name": name,
                                     "seconds_cpu": seconds, "converged": int(converged),
                                     "known_shift_px": known, "mean_error_px": error,
                                     "center_error_px": centre,
                                     "failure": int(not converged or (error is not None and error > 2)),
                                     "score": score, "message": message, "rejected": int(rejected),
                                     "mean_error_native_px": error_native,
                                     "failure_native": (int(not converged or error_native > 2)
                                                        if name in native and (error_native is not None or not converged)
                                                        else None)})
            stream.flush()
            print(f"{condition}: {len(names)} originals x {len(args.methods)} methods", flush=True)


if __name__ == "__main__":
    main()
