#!/usr/bin/env python3
"""L6: small / medium / large building detection rates and pixel-error breakdown for any TAG and protocol.

Thin wrapper over analyze.error_breakdown (component size terciles of the clean-region components,
a component counts as detected when >= 50% of its valid pixels are predicted). Needs the saved prediction
masks, i.e. folders ``v3p_<TAG>_<P>_<condition>/pred`` under --results.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from analyze import error_breakdown
from make_perturb import CONDITIONS


def detection_rates(breakdown):
    """Add detected/total ratios per size bin (None when a bin is empty)."""
    out = {}
    for condition, counts in breakdown.items():
        row = dict(counts)
        for size in ("small", "medium", "large"):
            total = counts[f"{size}_total"]
            row[f"{size}_rate"] = counts[f"{size}_detected"] / total if total else None
        out[condition] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True, help="levir_1024/test/label")
    parser.add_argument("--valid", type=Path, required=True, help="common valid masks")
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--protocols", nargs="+", default=["P1", "P2"],
                        help="P3 is not supported: error_breakdown scores against one label folder (unwarped); "
                             "a P3 run would silently use the wrong labels")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if "P3" in args.protocols:
        raise ValueError("P3 needs per-condition warped labels, which error_breakdown does not take")
    names = sorted(p.name for p in args.labels.glob("*.png"))
    if len(names) != 128:
        raise ValueError(f"expected 128 test labels, got {len(names)}")
    result = {}
    for tag in args.tags:
        result[tag] = {}
        for protocol in args.protocols:
            breakdown = error_breakdown(args.results, args.labels, args.valid, names, prefix=f"v3p_{tag}_{protocol}_")
            result[tag][protocol] = detection_rates(breakdown)
            print(tag, protocol, {c: round(result[tag][protocol][c]["small_rate"], 3) for c in ("clean", "T8", "T16")})
    args.output.mkdir(parents=True)
    (args.output / "l6_size_detection.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
