#!/usr/bin/env python3
"""L2 (EXPLORATORY): frame share FS from the teammate's per-image counts (R stack, v1 evaluation).

Input: <dir>/per_image_counts.npz with keys ``clean_0_none`` and ``P{1,2,3}_{mag}_{direction}``, each
(128, 4) = [tn, fp, fn, tp] per original image (scored region: 224x224 core of each 256 tile).
Same statistics as the S-stack: loss against the model's own clean F1, FS = (L_P1 - L_P2) / L_P1,
2000 paired bootstrap draws over the 128 originals, seed 2026, percentile interval.
These numbers are exploratory: the P1/P3 results of this data were seen before registration (plan v3.1, 4.3).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze_d as ad

DEFAULT_MODELS = {"official": "official_initial", "v1_clean": "ft_clean_s2026",
                  "v1_fixed": "ft_fixed_s2026", "v1_random": "ft_random_s2026"}
MAGNITUDES = (4, 8, 16)
DIRECTIONS = ("right", "left", "down", "up")


def as_confusion(counts):
    """(n, 4) [tn, fp, fn, tp] -> (n, 2, 2) [[tn, fp], [fn, tp]]."""
    return np.asarray(counts, np.int64).reshape(-1, 2, 2)


def frame_share(clean, p1, p2, draw):
    """FS with bootstrap interval from per-original confusions; null + flag when L_P1 is 0."""
    cb, cp = ad.f1_boot(clean, draw), ad.f1_point(clean)
    b1, p1p = ad.f1_boot(p1, draw), ad.f1_point(p1)
    b2, p2p = ad.f1_boot(p2, draw), ad.f1_point(p2)
    stat = ad.ratio_stat((cb - b1) - (cb - b2), cb - b1, (cp - p1p) - (cp - p2p), cp - p1p)
    return {"L_P1": cp - p1p, "L_P2": cp - p2p, "FS": stat}


def model_table(counts, draw):
    clean = as_confusion(counts["clean_0_none"])
    table = {"clean_f1": ad.f1_point(clean), "by_magnitude": {}}
    for magnitude in MAGNITUDES:
        row = {}
        for direction in DIRECTIONS:
            p1, p2 = (as_confusion(counts[f"{p}_{magnitude}_{direction}"]) for p in ("P1", "P2"))
            row[direction] = frame_share(clean, p1, p2, draw)
        pooled = [sum(as_confusion(counts[f"{p}_{magnitude}_{d}"]) for d in DIRECTIONS) for p in ("P1", "P2")]
        # pooled over directions: counts summed, clean counted once per direction for the same scale
        row["pooled"] = frame_share(clean * len(DIRECTIONS), pooled[0], pooled[1], draw)
        table["by_magnitude"][str(magnitude)] = row
    return table


def plot(result, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, table in result["models"].items():
        xs = list(MAGNITUDES)
        ys = [table["by_magnitude"][str(m)]["pooled"]["FS"]["point"] for m in xs]
        lo = [table["by_magnitude"][str(m)]["pooled"]["FS"]["ci95"][0] for m in xs]
        hi = [table["by_magnitude"][str(m)]["pooled"]["FS"]["ci95"][1] for m in xs]
        ax.errorbar(xs, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], marker="o", capsize=3, label=name)
    ax.set(xlabel="Translation (px)", ylabel="FS (pooled over 4 directions)", xticks=list(MAGNITUDES),
           title="L2 (exploratory): frame share from per-image counts")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, required=True, help="teammate code/results directory")
    parser.add_argument("--models", nargs="*", metavar="NAME=DIR", help=f"default {DEFAULT_MODELS}")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    models = dict(m.split("=", 1) for m in args.models) if args.models else DEFAULT_MODELS
    draw = ad.bootstrap_draws()
    result = {"status": "EXPLORATORY", "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128},
              "scored_region": "224x224 core per 256 tile (R stack, v1 evaluation)", "models": {}}
    for name, folder in models.items():
        with np.load(args.results_root / folder / "per_image_counts.npz") as data:
            counts = {key: data[key] for key in data.files}
        if counts["clean_0_none"].shape[0] != 128:
            raise ValueError(f"expected 128 originals: {folder}")
        result["models"][name] = model_table(counts, draw)
    args.output.mkdir(parents=True)
    (args.output / "l2_fs_exploratory.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, args.output / "l2_fs_exploratory.png")
    for name, table in result["models"].items():
        print(name, "clean F1 %.4f" % table["clean_f1"],
              {m: round(table["by_magnitude"][m]["pooled"]["FS"]["point"], 3) for m in table["by_magnitude"]})


if __name__ == "__main__":
    main()
