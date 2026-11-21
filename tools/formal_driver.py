#!/usr/bin/env python3
"""Formal decision drivers (D2, D6, D4/D5 registration part, D9, L9) over the cloud results.

Every subcommand writes one JSON with the decision AND its evidence fields next to the numbers; thresholds come from
the registrations (v2.0, v3.1 addendum, addendum 2) and are never adjusted here.
    formal_driver.py d2 --cloud project/cloud_ops/results --output analysis/formal/d2
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

import analyze_d as ad


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def training_facts(log_path):
    text = Path(log_path).read_text()
    best = re.findall(r"Historical_best_acc = ([\d.]+) \(at epoch (\d+)\)", text)
    return {"validation_evaluations": text.count("Begin evaluation"),
            "final_best_val_mF1": float(best[-1][0]) if best else None,
            "best_epoch": int(best[-1][1]) if best else None,
            "max_epochs": int(re.search(r"max_epochs: (\d+)", text).group(1)),
            "run_test_flag": re.search(r"run_test: (\w+)", text).group(1),
            "a_misalign": {k: float(re.search(rf"{k}: ([\d.]+)", text).group(1))
                           for k in ("a_misalign_prob", "a_misalign_max_shift", "a_misalign_max_rot")},
            "log_sha256": sha256(log_path)}


def d2(args):
    cloud = args.cloud
    items = {"base_seed0": ("f1_base_seed0", "test_f1_base_seed0"), "bit_seed1": ("f2_bit_seed1", "test_f2_bit_seed1")}
    out = {"decision": "D2", "registration": "06_正式阶段事先登记_v2.0.md (D2)",
           "rule": "test full-image clean F1 >= threshold; a model below the threshold still enters D1, with all figures flagged",
           "models": {}}
    for tag, (folder, test_dir) in items.items():
        metrics_path = cloud / folder / "results" / test_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text())
        f1 = metrics["metrics"]["f1"] * 100
        result = ad.d2(f1, tag)
        out["models"][tag] = {
            **result, "margin_points": f1 - result["threshold"], "verdict": "pass" if result["passed"] else "below threshold",
            "evidence": {"metrics_json": str(metrics_path.relative_to(cloud)), "metrics_sha256": sha256(metrics_path),
                         "net": metrics["net"], "valid_pixels": metrics["valid_pixels"],
                         "checkpoint_sha256": metrics["checkpoint_sha256"], "swap_inputs": metrics.get("swap_inputs", False),
                         "training": training_facts(cloud / folder / "checkpoints" / folder / "log.txt")}}
    out["all_passed"] = all(m["passed"] for m in out["models"].values())
    args.output.mkdir(parents=True)
    (args.output / "d2.json").write_text(json.dumps(out, indent=2) + "\n")
    for tag, m in out["models"].items():
        print(tag, "F1 %.3f" % m["f1"], "threshold", m["threshold"], m["verdict"], "margin %+.3f" % m["margin_points"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("d2")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d2)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
