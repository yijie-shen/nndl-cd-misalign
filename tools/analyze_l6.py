#!/usr/bin/env python3
"""L6: small / medium / large building detection rates and pixel-error breakdown for any TAG and protocol.

Thin wrapper over analyze.error_breakdown (component size terciles of the clean-region components,
a component counts as detected when >= 50% of its valid pixels are predicted). P3 scores against labels warped on the fly (no disk use). Needs the saved prediction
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


def p3_label_provider(labels, params):
    """label_for for P3: the LEVIR label warped into the perturbed-B frame with the saved P1 parameters."""
    from warp_labels import warp_label

    def label_for(condition, name):
        with Image.open(Path(labels) / name) as image:
            label = np.asarray(image.convert("L"))
        meta = json.loads((Path(params) / condition / f"{Path(name).stem}.json").read_text()) if condition != "clean" \
            else {"kind": "clean"}
        return warp_label(label, meta)[0] > 0
    return label_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True, help="levir_1024/test/label")
    parser.add_argument("--valid", type=Path, required=True, help="common valid masks")
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--protocols", nargs="+", default=["P1", "P2"])
    parser.add_argument("--params", type=Path, help="params_p1 (needed for P3: labels are warped on the fly)")
    parser.add_argument("--note", default="", help="why this run was made / which result it replaces (stored in the JSON)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if "P3" in args.protocols and not args.params:
        raise ValueError("P3 needs --params to warp the labels")
    names = sorted(p.name for p in args.labels.glob("*.png"))
    if len(names) != 128:
        raise ValueError(f"expected 128 test labels, got {len(names)}")
    result = {}
    for tag in args.tags:
        result[tag] = {}
        for protocol in args.protocols:
            label_for = p3_label_provider(args.labels, args.params) if protocol == "P3" else None
            breakdown = error_breakdown(args.results, args.labels, args.valid, names, prefix=f"v3p_{tag}_{protocol}_",
                                        label_for=label_for)
            result[tag][protocol] = detection_rates(breakdown)
            print(tag, protocol, {c: round(result[tag][protocol][c]["small_rate"], 3) for c in ("clean", "T8", "T16")})
    args.output.mkdir(parents=True)
    result["_meta"] = {"valid_masks": str(args.valid), "labels": str(args.labels), "protocols": args.protocols, "note": args.note,
                       "p3_labels": "warped on the fly with params_p1" if "P3" in args.protocols else None}
    (args.output / "l6_size_detection.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
