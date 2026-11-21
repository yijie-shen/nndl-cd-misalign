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


def originals_from_tiles(names):
    """Tile names test_<n>_<row>_<col>.png -> original test_<n>.png (full-image runs store tile-level clusters)."""
    return np.array(["_".join(Path(n).stem.split("_")[:-2]) + ".png" for n in names])


def per_original_cm(npz_path, regroup=False):
    names, originals, cm = ad.load_cm(npz_path)
    if regroup:
        originals = originals_from_tiles(names)
    unique = np.unique(originals)
    if len(names) != 2048 or len(unique) != 128:
        raise ValueError(f"expected 2048 tiles in 128 originals: {npz_path}")
    return unique, np.stack([cm[originals == o].sum(axis=0) for o in unique])


def d6(args):
    cloud, b1 = args.cloud, args.cloud / "b1" / "results_small"
    full_noswap = {"base_seed0": cloud / "f1_base_seed0/results/test_f1_base_seed0",
                   "bit_seed1": cloud / "f2_bit_seed1/results/test_f2_bit_seed1",
                   "bit_seed0": args.bit_seed0_full}
    draw = ad.bootstrap_draws()
    out = {"decision": "D6", "registration": "事先登记增补_v3.1_D6-D9 (D6), 06 v2.0 bootstrap",
           "rule": {"bit": "G >= 5 points and CI lower bound > 0 -> order-asymmetric",
                    "base": "|G| must be <= 0.01 points, otherwise pipeline error (stop)"},
           "G_definition": "G = F1(A,B) - F1(B,A) on clean test; primary = common valid area (valid_v3p), full image = descriptive",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}, "models": {}}
    ref = None
    for tag in ("bit_seed0", "bit_seed1", "base_seed0"):
        row = {}
        for version, a_path, b_path, regroup in (
                ("common_valid", b1 / f"b1_{tag}_valid_noswap", b1 / f"b1_{tag}_valid_swap", False),
                ("full_image", full_noswap[tag], b1 / f"b1_{tag}_full_swap", True)):
            names_a, cm_a = per_original_cm(a_path / "cm_per_image.npz", regroup)
            names_b, cm_b = per_original_cm(b_path / "cm_per_image.npz", regroup)
            if not np.array_equal(names_a, names_b):
                raise ValueError("original order differs")
            ref = names_a if ref is None else ref
            if not np.array_equal(ref, names_a):
                raise ValueError("original order differs across models")
            g_boot = ad.f1_boot(cm_a, draw) - ad.f1_boot(cm_b, draw)
            g = ad.f1_point(cm_a) - ad.f1_point(cm_b)
            row[version] = {"F1_AB": ad.f1_point(cm_a), "F1_BA": ad.f1_point(cm_b), "G": g, "G_ci95": ad.interval(g_boot),
                            "sources": [str(a_path.relative_to(cloud) if a_path.is_relative_to(cloud) else a_path),
                                        str(b_path.relative_to(cloud))]}
        g = row["common_valid"]["G"]
        ci = row["common_valid"]["G_ci95"]
        if tag.startswith("base"):
            ok = abs(g) <= 0.01 and abs(row["full_image"]["G"]) <= 0.01
            row["verdict"] = "symmetric (code self-check passed)" if ok else "PIPELINE ERROR: |G| > 0.01 points"
            row["pipeline_ok"] = bool(ok)
        else:
            row["verdict"] = "order-asymmetric" if g >= 5 and ci[0] > 0 else "not order-asymmetric"
        out["models"][tag] = row
    out["expectation_note"] = ("D6 expectation was influenced by the official-weights result (36.5% vs 90.3%), "
                               "see plan v3.1 section 4.3")
    args.output.mkdir(parents=True)
    (args.output / "d6.json").write_text(json.dumps(out, indent=2) + "\n")
    for tag, row in out["models"].items():
        print(tag, {v: (round(r["F1_AB"], 3), round(r["F1_BA"], 3), round(r["G"], 4), [round(x, 3) for x in r["G_ci95"]])
                    for v, r in ((k, row[k]) for k in ("common_valid", "full_image"))}, row["verdict"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("d2")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d2)
    p = sub.add_parser("d6")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--bit-seed0-full", type=Path, required=True,
                   help="full-image clean test run of BIT seed0 (validation-stage v5_own_bit_test; same checkpoint as the cloud's)")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d6)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
