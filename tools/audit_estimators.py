#!/usr/bin/env python3
"""L3: displacement-estimator audit on CPU (phase correlation, multi-scale ECC, ORB+RANSAC).

Perturbed image A' = A shifted by the known translation T1/T2/T4/T8/T16 (make_perturb conventions,
zero-filled) plus the unperturbed 'clean' level; estimators measure the displacement of A' relative to B.
Per image, level and method one row is written (128 rows per method and level on test, 64 on val).

Frozen settings (decided before the test split was touched; no tuning was done):
  phase  gradient-magnitude phase correlation, Hanning window, accept if response >= .05 and |shift| <= 32
         (core of the teammate's phase_estimate); invalid A' pixels filled with 128
  ecc    register_a_to_b.register_ecc with the translation model (scales .25/.5/1, 100 it, eps 1e-6, gauss 5,
         label-dilated-31x31 exclusion mask)
  orb    register_a_to_b.register_orb (5000 features, partial affine RANSAC, 3 px)
Error = |estimated displacement - known added displacement|; errors also given relative to the known displacement
PLUS the image's native A/B offset measured by V7 (ECC), because LEVIR's A and B are not perfectly registered.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from make_perturb import image_parameters, transform
import register_a_to_b as reg

LEVELS = ("clean", "T1", "T2", "T4", "T8", "T16")
METHODS = ("phase", "ecc", "orb")
FIELDS = ["split", "level", "method", "name", "accepted", "est_dx", "est_dy", "known_dx", "known_dy",
          "err_known_px", "err_known_plus_native_px", "seconds_cpu", "message"]


def gradient(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))


def estimate_phase(a_pert, a_valid, b, max_shift=32):
    """Displacement (dx, dy) of A' relative to B, or None when rejected."""
    cv2.setNumThreads(1)
    source = np.where((a_valid > 0)[..., None], a_pert, np.uint8(128))
    h, w = b.shape[:2]
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (sx, sy), response = cv2.phaseCorrelate(gradient(b), gradient(source), window)
    ok = bool(np.isfinite([sx, sy, response]).all() and response >= .05 and max(abs(sx), abs(sy)) <= max_shift)
    return ((sx, sy) if ok else None), float(response)


def estimate_ecc(a_pert, a_valid, b, label):
    warp, score = reg.register_ecc(a_pert, a_valid, b, reg.unchanged_mask(label), cv2.MOTION_TRANSLATION)
    return (-warp[0, 2], -warp[1, 2]), score


def estimate_orb(a_pert, a_valid, b):
    warp, score = reg.register_orb(a_pert, a_valid, b)
    centre = np.array([[(b.shape[1] - 1) / 2, (b.shape[0] - 1) / 2]])
    moved = reg.affine_points(warp, centre)[0]
    return (centre[0, 0] - moved[0], centre[0, 1] - moved[1]), score


def run_estimator(method, a_pert, a_valid, b, label):
    """Return (displacement or None, message)."""
    try:
        if method == "phase":
            shift, response = estimate_phase(a_pert, a_valid, b)
            return shift, "" if shift is not None else f"rejected (response {response:.3f})"
        if method == "ecc":
            return estimate_ecc(a_pert, a_valid, b, label)[0], ""
        return estimate_orb(a_pert, a_valid, b)[0], ""
    except (cv2.error, ValueError) as exc:
        return None, str(exc)


def load_native(v7_path, split):
    """V7 per-image native A->B displacement (ECC), keyed by image name; empty when absent."""
    records = json.loads(Path(v7_path).read_text())
    return {r["name"]: r["shift"]["ecc"] for r in records
            if r.get("split") == split and r.get("shift") and r["shift"].get("ecc") is not None}


def summarize(rows):
    out = {}
    for method in METHODS:
        out[method] = {}
        for level in LEVELS:
            sel = [r for r in rows if r["method"] == method and r["level"] == level]
            if not sel:
                continue
            ok = [r for r in sel if r["accepted"]]
            err = np.array([r["err_known_px"] for r in ok]) if ok else np.array([np.nan])
            both = np.array([r["err_known_plus_native_px"] for r in ok if r["err_known_plus_native_px"] is not None]
                            or [np.nan])
            out[method][level] = {
                "rows": len(sel), "accepted": len(ok), "accept_rate": len(ok) / len(sel),
                "err_known_median": float(np.nanmedian(err)), "err_known_p90": float(np.nanquantile(err, .9)),
                "err_known_mean": float(np.nanmean(err)),
                "err_vs_known_plus_native_median": float(np.nanmedian(both)),
                "err_vs_known_plus_native_p90": float(np.nanquantile(both, .9)),
                "fraction_err_over_2px_of_all": float(np.mean([(not r["accepted"]) or r["err_known_px"] > 2 for r in sel])),
                "cpu_seconds_median": float(np.median([r["seconds_cpu"] for r in sel])),
                "cpu_seconds_total": float(sum(r["seconds_cpu"] for r in sel))}
    return out


def zero_shift_vs_native(rows, native):
    """Zero-displacement estimates against the V7 native offset (sign convention reported both ways)."""
    out = {}
    for method in METHODS:
        pairs = [((r["est_dx"], r["est_dy"]), native[r["name"]]) for r in rows
                 if r["method"] == method and r["level"] == "clean" and r["accepted"] and r["name"] in native]
        if not pairs:
            continue
        est = np.array([p[0] for p in pairs])
        nat = np.array([p[1] for p in pairs])
        out[method] = {"n": len(pairs),
                       "median_norm_estimate": float(np.median(np.linalg.norm(est, axis=1))),
                       "median_norm_v7_native": float(np.median(np.linalg.norm(nat, axis=1))),
                       "median_diff_if_est_equals_native": float(np.median(np.linalg.norm(est - nat, axis=1))),
                       "median_diff_if_est_equals_minus_native": float(np.median(np.linalg.norm(est + nat, axis=1))),
                       "pearson_dx": float(np.corrcoef(est[:, 0], nat[:, 0])[0, 1]),
                       "pearson_dy": float(np.corrcoef(est[:, 1], nat[:, 1])[0, 1])}
    return out


def read_rows(path):
    """Rows of a previous estimates.csv with their original types."""
    num = lambda v: None if v in ("", None) else float(v)
    rows = []
    with Path(path).open(newline="") as stream:
        for r in csv.DictReader(stream):
            r.update(accepted=r["accepted"] == "True", seconds_cpu=float(r["seconds_cpu"]))
            for key in ("est_dx", "est_dy", "known_dx", "known_dy", "err_known_px", "err_known_plus_native_px"):
                r[key] = num(r[key])
            rows.append(r)
    return rows


def write_summary(rows, native, split, output):
    names = sorted({r["name"] for r in rows})
    summary = {"split": split, "images": len(names), "levels": list(LEVELS), "summary": summarize(rows),
               "zero_shift_vs_v7_native": zero_shift_vs_native(rows, native)}
    (Path(output) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="levir_1024/<split> (A, B, label)")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--v7", type=Path, required=True, help="results/v7_full_*/v7_label_frame.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="smoke test only")
    parser.add_argument("--summarize-only", action="store_true",
                        help="recompute summary.json from the existing OUTPUT/estimates.csv (no estimation)")
    args = parser.parse_args()
    if args.summarize_only:
        summary = write_summary(read_rows(args.output / "estimates.csv"), load_native(args.v7, args.split),
                                args.split, args.output)
        print(json.dumps(summary["summary"]["ecc"]["T16"], indent=1))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    names = sorted(p.name for p in (args.data / "A").glob("*.png"))[:args.limit]
    if not args.limit and len(names) != {"val": 64, "test": 128}[args.split]:
        raise ValueError(f"unexpected number of images: {len(names)}")
    native = load_native(args.v7, args.split)
    args.output.mkdir(parents=True)
    rows = []
    load = lambda path, mode: np.asarray(Image.open(path).convert(mode)).copy()
    with (args.output / "estimates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for name in names:
            a, b, label = (load(args.data / d / name, m) for d, m in (("A", "RGB"), ("B", "RGB"), ("label", "L")))
            for level in LEVELS:
                a_pert, a_valid, meta = transform(a, level, image_parameters(name))
                known = (meta.get("dx", 0.0), meta.get("dy", 0.0)) if level != "clean" else (0.0, 0.0)
                nat = native.get(name)
                for method in METHODS:
                    started = time.process_time()
                    shift, message = run_estimator(method, a_pert, a_valid, b, label)
                    seconds = time.process_time() - started
                    row = {"split": args.split, "level": level, "method": method, "name": name,
                           "accepted": shift is not None, "est_dx": None, "est_dy": None,
                           "known_dx": known[0], "known_dy": known[1], "err_known_px": None,
                           "err_known_plus_native_px": None, "seconds_cpu": seconds, "message": message}
                    if shift is not None:
                        row.update(est_dx=float(shift[0]), est_dy=float(shift[1]),
                                   err_known_px=float(np.hypot(shift[0] - known[0], shift[1] - known[1])))
                        if nat is not None:
                            # A' = A shifted by `known`; A relative to B is -native (V7 gives the A->B displacement)
                            row["err_known_plus_native_px"] = float(np.hypot(shift[0] - known[0] + nat[0],
                                                                             shift[1] - known[1] + nat[1]))
                    rows.append(row)
                    writer.writerow(row)
            stream.flush()
    summary = write_summary(rows, native, args.split, args.output)
    print(json.dumps(summary["summary"]["ecc"], indent=1))


if __name__ == "__main__":
    main()
