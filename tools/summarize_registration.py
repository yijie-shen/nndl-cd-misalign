#!/usr/bin/env python3
"""Summarize V4 recovery and registration failures from saved inference output."""
import argparse
import csv
import json
import statistics
from pathlib import Path

from make_perturb import CONDITIONS
from register_baselines import METHODS


def score(path):
    result = json.loads(path.read_text())
    return result["metrics"]["f1"] * 100, result["valid_pixels"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    clean, clean_pixels = score(args.results / "v3_clean" / "metrics.json")
    methods = list(METHODS) + ["orb", "oracle"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", "method", "clean_f1_points", "raw_f1_points",
                                                    "registered_f1_points", "recovery_fraction", "valid_pixel_fraction_of_clean", "failure_fraction",
                                                    "median_cpu_seconds_per_original"])
        writer.writeheader()
        for condition in CONDITIONS[1:]:
            raw, raw_pixels = score(args.results / f"v3_{condition}" / "metrics.json")
            if raw_pixels != clean_pixels:
                raise ValueError(f"V3 common-valid pixel count differs for {condition}")
            for method in methods:
                registered, registered_pixels = score(args.results / f"v4_{method}_{condition}" / "metrics.json")
                with (args.logs / f"register_{method}_{condition}.csv").open(newline="") as log:
                    rows = list(csv.DictReader(log))
                if len(rows) != 128:
                    raise ValueError(f"expected 128 registration records for {method}/{condition}, got {len(rows)}")
                writer.writerow({"condition": condition, "method": method, "clean_f1_points": clean,
                                 "raw_f1_points": raw, "registered_f1_points": registered,
                                 "recovery_fraction": (registered - raw) / (clean - raw) if clean != raw else "",
                                 "valid_pixel_fraction_of_clean": registered_pixels / clean_pixels,
                                 "failure_fraction": sum(int(row["failure"]) for row in rows) / len(rows),
                                 "median_cpu_seconds_per_original": statistics.median(float(row["seconds_cpu"]) for row in rows)})
    print(args.output)


if __name__ == "__main__":
    main()
