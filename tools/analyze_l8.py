#!/usr/bin/env python3
"""L8 (EXPLORATORY): does the native A/B displacement of each image explain the direction asymmetry?

Pre-stated expectation (written before the analysis was run): a synthetic shift v applied to A adds to the
native displacement d_i of A relative to B, so the residual misalignment is |v + d_i|. Shifts that point the same
way as d_i (u.d_i > 0, u = v/|v|) therefore give LARGER P2 losses: Spearman(u.d_i, loss_i,k) > 0.

Definitions
  d_i       = -(V7 ECC A->B displacement of image i)   (A relative to B; verified: ECC estimate at zero shift = -V7 ecc)
  loss_i,k  = F1_i(clean) - F1_i(P2, shift m px in direction k), per original image from per_image_counts.npz
              (images without any clean positive/prediction are dropped)
  statistic = Spearman correlation over (image, direction) pairs; 95% interval by 2000 resamples of images
              (seed 2026, all four directions of an image move together); also per-direction means.
Everything here is exploratory (P2 data and V7 were seen before this analysis).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import analyze_d as ad
from analyze_l2 import DEFAULT_MODELS

UNIT = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
DIRECTIONS = tuple(UNIT)


def per_image_f1(counts):
    """(n, 4) [tn, fp, fn, tp] -> F1 per image (NaN when 2tp+fp+fn == 0)."""
    c = np.asarray(counts, float)
    den = 2 * c[:, 3] + c[:, 1] + c[:, 2]
    return np.divide(2 * c[:, 3], den, out=np.full(len(c), np.nan), where=den > 0)


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def correlation(projection, loss, draws):
    """projection, loss: (images, 4). Image-cluster bootstrap of the pooled Spearman correlation."""
    point = spearman(projection.ravel(), loss.ravel())
    boots = np.array([spearman(projection[d].ravel(), loss[d].ravel()) for d in draws])
    return {"spearman": point, "ci95": np.nanquantile(boots, [.025, .975]).tolist(),
            "images": int(projection.shape[0]), "pairs": int(projection.size),
            "direction_confirmed": bool(point > 0 and np.nanquantile(boots, .025) > 0)}


def analyse(names, counts, native, magnitude, reliable=None):
    """counts: dict key -> (n,4); native: name -> V7 ecc (dx, dy); returns the result dict for one magnitude."""
    clean = per_image_f1(counts["clean_0_none"])
    keep = [i for i, n in enumerate(names) if n in native and not np.isnan(clean[i])
            and (reliable is None or n in reliable)]
    d = -np.array([native[names[i]] for i in keep], float)                   # A relative to B
    projection = np.stack([d @ np.array(UNIT[k], float) for k in DIRECTIONS], axis=1)
    loss = np.stack([clean[keep] - per_image_f1(counts[f"P2_{magnitude}_{k}"])[keep] for k in DIRECTIONS], axis=1)
    ok = ~np.isnan(loss).any(axis=1)
    projection, loss = projection[ok], loss[ok]
    draws = np.random.default_rng(2026).integers(0, len(projection), (2000, len(projection)))
    out = correlation(projection, loss, draws)
    out["per_direction"] = {k: {"mean_projection_px": float(projection[:, j].mean()),
                                "mean_loss_points": float(100 * loss[:, j].mean())} for j, k in enumerate(DIRECTIONS)}
    out["median_native_norm_px"] = float(np.median(np.linalg.norm(d[ok], axis=1)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, required=True, help="teammate code/results directory")
    parser.add_argument("--v7", type=Path, required=True, help="v7_label_frame.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    records = [r for r in json.loads(args.v7.read_text())
               if r["split"] == "test" and r.get("shift") and r["shift"].get("ecc") is not None]
    native = {r["name"]: r["shift"]["ecc"] for r in records}
    reliable = {r["name"] for r in records if r["shift"].get("reliable")}
    result = {"status": "EXPLORATORY", "expectation": "Spearman(u.d, loss) > 0", "native_images": len(native),
              "reliable_images": len(reliable), "models": {}}
    for model, folder in DEFAULT_MODELS.items():
        with np.load(args.results_root / folder / "per_image_counts.npz") as data:
            counts = {k: data[k] for k in data.files}
        names = sorted(f"test_{i}.png" for i in range(1, 129))
        if counts["clean_0_none"].shape[0] != len(names):
            raise ValueError("unexpected image count")
        result["models"][model] = {str(m): {"all_with_native": analyse(names, counts, native, m),
                                            "reliable_only": analyse(names, counts, native, m, reliable)}
                                   for m in (4, 8, 16)}
    args.output.mkdir(parents=True)
    (args.output / "l8_direction_asymmetry_exploratory.json").write_text(json.dumps(result, indent=2) + "\n")
    for model, table in result["models"].items():
        r = table["16"]["all_with_native"]
        print(model, "16 px: rho=%.3f ci=[%.3f, %.3f] n=%d" % (r["spearman"], *r["ci95"], r["images"]))


if __name__ == "__main__":
    main()
