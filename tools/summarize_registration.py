#!/usr/bin/env python3
"""Summarize V4 recovery and registration failures from saved inference output."""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

from analyze import assemble
from make_perturb import CONDITIONS
from register_baselines import METHODS


def score(path):
    result = json.loads(path.read_text())
    return result["metrics"]["f1"] * 100, result["valid_pixels"]


def paired_scores(clean_pred, raw_pred, labels, valid_dir, names):
    counts = np.zeros((2, 3), dtype=np.int64)
    pixels = 0
    for name in names:
        with Image.open(labels / name) as image:
            truth = np.asarray(image) == 255
        with Image.open(valid_dir / name) as image:
            valid = np.asarray(image) > 0
        pixels += int(valid.sum())
        for index, pred_dir in enumerate((clean_pred, raw_pred)):
            pred = assemble(pred_dir, name)
            counts[index] += [np.count_nonzero(valid & truth & pred),
                              np.count_nonzero(valid & ~truth & pred),
                              np.count_nonzero(valid & truth & ~pred)]
    scores = 200 * counts[:, 0] / (2 * counts[:, 0] + counts[:, 1] + counts[:, 2])
    return scores, pixels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    clean, clean_pixels = score(args.results / "v3_clean" / "metrics.json")
    methods = list(METHODS) + ["orb", "oracle"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", "method", "clean_f1_on_registered_valid",
                                                    "raw_f1_on_registered_valid", "registered_f1_points", "recovery_fraction",
                                                    "valid_pixel_fraction_of_clean", "failure_fraction",
                                                    "median_cpu_seconds_per_original"])
        writer.writeheader()
        for condition in CONDITIONS[1:]:
            raw, raw_pixels = score(args.results / f"v3_{condition}" / "metrics.json")
            if raw_pixels != clean_pixels:
                raise ValueError(f"V3 common-valid pixel count differs for {condition}")
            for method in methods:
                registered, registered_pixels = score(args.results / f"v4_{method}_{condition}" / "metrics.json")
                valid_dir = args.results / f"v4_{method}_{condition}" / "valid"
                names = sorted(path.name for path in valid_dir.glob("*.png"))
                if len(names) != 128:
                    raise ValueError(f"expected 128 registered valid masks for {method}/{condition}, got {len(names)}")
                (clean_same, raw_same), mask_pixels = paired_scores(
                    args.results / "v3_clean" / "pred", args.results / f"v3_{condition}" / "pred",
                    args.labels, valid_dir, names)
                if mask_pixels != registered_pixels:
                    raise ValueError(f"registered valid pixel count differs for {method}/{condition}")
                with (args.logs / f"register_{method}_{condition}.csv").open(newline="") as log:
                    rows = list(csv.DictReader(log))
                if len(rows) != 128:
                    raise ValueError(f"expected 128 registration records for {method}/{condition}, got {len(rows)}")
                writer.writerow({"condition": condition, "method": method,
                                 "clean_f1_on_registered_valid": clean_same,
                                 "raw_f1_on_registered_valid": raw_same, "registered_f1_points": registered,
                                 "recovery_fraction": (registered - raw_same) / (clean_same - raw_same) if clean_same > raw_same else "",
                                 "valid_pixel_fraction_of_clean": registered_pixels / clean_pixels,
                                 "failure_fraction": sum(int(row["failure"]) for row in rows) / len(rows),
                                 "median_cpu_seconds_per_original": statistics.median(float(row["seconds_cpu"]) for row in rows)})
    print(args.output)


if __name__ == "__main__":
    main()
