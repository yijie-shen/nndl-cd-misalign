#!/usr/bin/env python3
"""Formal decision drivers (D2, D6, D4/D5 registration part, D9, L9) over the cloud results.

Every subcommand writes one JSON with the decision AND its evidence fields next to the numbers; thresholds come from
the registrations (v2.0, v3.1 addendum, addendum 2) and are never adjusted here.
    formal_driver.py d2 --cloud project/cloud_ops/results --output analysis/formal/d2
"""
import argparse
import csv
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import analyze_d as ad
import register_a_to_b as reg
from analyze import assemble
from make_perturb import CONDITIONS, image_parameters, transform


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def training_facts(log_path):
    text = Path(log_path).read_text()
    best = re.findall(r"Historical_best_acc ?= ?([\d.]+) \(at epoch (\d+)\)", text)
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
                            "F1_AB_ci95": ad.interval(ad.f1_boot(cm_a, draw)), "F1_BA_ci95": ad.interval(ad.f1_boot(cm_b, draw)),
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


# ----------------------------------------------------------------------------------------------- D4 / D5 (registration)
VARIANTS = {"ecc": ("main", "ecc"), "orb": ("main", "orb"), "ecc_reject": ("rej", "ecc")}
TAG_OF = {("ecc", "bit_seed0"): "reg_ecc_bit_seed0", ("ecc", "bit_seed1"): "reg_ecc_bit_seed1",
          ("orb", "bit_seed0"): "reg_orb_bit_seed0", ("orb", "bit_seed1"): "reg_orb_bit_seed1",
          ("ecc_reject", "bit_seed0"): "regrej_ecc_bit_seed0", ("ecc_reject", "bit_seed1"): "regrej_ecc_bit_seed1"}


def cm_in(pred, truth, valid):
    return [[int((valid & ~truth & ~pred).sum()), int((valid & ~truth & pred).sum())],
            [int((valid & truth & ~pred).sum()), int((valid & truth & pred).sum())]]


def region_worker(job):
    """Per original: registered-valid region and the clean/raw confusions inside it, for every variant and condition.

    Re-derives the registrations (same code, same inputs) because the cloud kept only per-tile confusions; the cloud's
    per-image pixel counts and error logs are used afterwards to verify the reproduction."""
    name, data, valid_dir, pred_root, base_prefix = job
    cv2.setNumThreads(1)
    load = lambda path, mode: np.asarray(Image.open(path).convert(mode)).copy()
    a, b = load(data / "A" / name, "RGB"), load(data / "B" / name, "RGB")
    label = load(data / "label" / name, "L")
    truth = label == 255
    common = load(valid_dir / name, "L")
    clean_pred = assemble(pred_root / f"v3p_{base_prefix}_P1_clean" / "pred", name)
    out = {}
    for condition in CONDITIONS[1:]:
        a_pert, a_valid, meta = transform(a, condition, image_parameters(name))
        raw_pred = assemble(pred_root / f"v3p_{base_prefix}_P2_{condition}" / "pred", name)
        warps = {}
        warps["ecc"] = reg.run_method("ecc", condition, a_pert, a_valid, b, label, meta)[0]
        warps["orb"] = reg.run_method("orb", condition, a_pert, a_valid, b, label, meta)[0]
        warps["ecc_reject"] = None if reg.rejects(warps["ecc"], a.shape[:2]) else warps["ecc"]
        for variant, warp in warps.items():
            _, valid = reg.apply_registration(a_pert, a_valid, warp, common)
            region = valid > 0
            measured = warp is not None or variant == "ecc_reject"
            out[(variant, condition)] = {
                "region_pixels": int(region.sum()), "clean_cm": cm_in(clean_pred, truth, region),
                "raw_cm": cm_in(raw_pred, truth, region),
                "mean_error_px": reg.geometric_error(meta, warp, a.shape[:2]) if measured else None,
                "converged": warps["ecc" if variant != "orb" else "orb"] is not None}
    return name, out


def read_log(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def d4_primary(args, results, names, draw):
    """Main D4 decision only: BIT seed0 + ECC (no protection), T16. Exact cell; nothing approximate is written."""
    cloud, f4 = args.cloud, args.cloud / "f4"
    condition, tag = "T16", TAG_OF[("ecc", "bit_seed0")]
    reg_names, reg_cm = per_original_cm(f4 / "results_small" / f"v3p_{tag}_P2_{condition}" / "cm_per_image.npz")
    region = np.array([results[n][("ecc", condition)]["region_pixels"] for n in names])
    if not (np.array_equal(reg_names, np.array(names)) and np.array_equal(reg_cm.sum(axis=(1, 2)), region)):
        raise ValueError("the local registered region does not reproduce the cloud's pixel counts: cell is not exact")
    clean = np.array([results[n][("ecc", condition)]["clean_cm"] for n in names])
    raw = np.array([results[n][("ecc", condition)]["raw_cm"] for n in names])
    stats = ad.d4(clean, raw, reg_cm, draw)
    log = [r for r in read_log(f4 / "reg_logs" / f"main_{condition}.csv") if r["method"] == "ecc"]
    def differs(r):
        mine = results[r["name"]][("ecc", condition)]["mean_error_px"]
        theirs = float(r["mean_error_px"]) if r["mean_error_px"] not in ("", None) else None
        return (mine is None) != (theirs is None) or (mine is not None and abs(mine - theirs) > 1e-3)
    mismatches = sum(1 for r in log if differs(r))
    max_diff = max((abs(results[r["name"]][("ecc", condition)]["mean_error_px"] - float(r["mean_error_px"]))
                    for r in log if r["mean_error_px"] not in ("", None)
                    and results[r["name"]][("ecc", condition)]["mean_error_px"] is not None), default=0.0)
    out = {"decision": "D4 (main decision only)", "registration": "06 v2.0 (D4)",
           "rule": "BIT seed0 + ECC (per-family model, no protection): Rec(T16) >= 0.5 and CI lower bound > 0 -> effective",
           "cell": {"method": "ecc", "model": "bit_seed0", "condition": condition},
           "exactness": ("exact: clean and raw F1 recomputed inside the registered valid area AND common valid area from the "
                         "saved predictions; the local region reproduces the cloud's per-image pixel counts for all 128 images "
                         f"and the cloud's per-image error log ({len(log) - mismatches}/{len(log)} rows equal within 1e-3 px; "
                         f"largest difference {max_diff:.3f} px)"),
           "clean_f1": stats["clean_f1"], "raw_f1": stats["raw_f1"], "registered_f1": stats["registered_f1"], "Rec": stats["Rec"],
           "verdict": ad.d4_verdict(stats["Rec"]),
           "other_cells": "not part of this output; computed exactly once the cloud's registered-valid masks are returned",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}}
    args.output.mkdir(parents=True)
    (args.output / "d4_primary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("clean_f1", "raw_f1", "registered_f1", "Rec", "verdict")}, indent=1), mismatches, len(log))


def d4(args):
    cloud, f4 = args.cloud, args.cloud / "f4"
    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    if len(names) != 128:
        raise ValueError("expected 128 test originals")
    jobs = [(n, args.data, args.valid, args.local_results, "own") for n in names]
    import pickle
    if args.cache and args.cache.exists():
        results = pickle.loads(args.cache.read_bytes())
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = dict(pool.map(region_worker, jobs, chunksize=2))
        if args.cache:
            args.cache.write_bytes(pickle.dumps(results))
    draw = ad.bootstrap_draws()
    originals = np.array(names)
    if args.primary_only:
        return d4_primary(args, results, names, draw)
    out = {"decision": "D4", "registration": "06 v2.0 (D4), addendum 2 (rejection-rule sensitivity, failure definitions)",
           "definition": "Rec(c) = (F1_registered - F1_raw) / (F1_clean - F1_raw), all three inside (registered valid AND common valid); "
                         "decision: BIT seed0 + ECC (per-family model, no protection), Rec(T16) >= 0.5 and CI lower bound > 0",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}, "variants": {}, "validation": {}}
    log_rows = {v: {} for v in VARIANTS}
    for variant, (kind, method) in VARIANTS.items():
        rows = []
        for condition in CONDITIONS[1:]:
            rows += [r for r in read_log(f4 / "reg_logs" / f"{kind}_{condition}.csv") if r["method"] == method]
        log_rows[variant] = rows
    for variant in VARIANTS:
        out["variants"][variant] = {}
        for seed in ("bit_seed0", "bit_seed1"):
            tag = TAG_OF[(variant, seed)]
            per_condition = {}
            for condition in CONDITIONS[1:]:
                reg_dir = f4 / "results_small" / f"v3p_{tag}_P2_{condition}"
                reg_names, reg_cm = per_original_cm(reg_dir / "cm_per_image.npz")
                if not np.array_equal(reg_names, originals):
                    raise ValueError("original order differs")
                region = np.array([results[n][(variant, condition)]["region_pixels"] for n in names])
                px_ok = bool(np.array_equal(reg_cm.sum(axis=(1, 2)), region))
                entry = {"region_pixels_match_cloud_per_original": px_ok, "region_pixels_total": int(region.sum())}
                if seed == "bit_seed0" and px_ok:
                    clean = np.array([results[n][(variant, condition)]["clean_cm"] for n in names])
                    raw = np.array([results[n][(variant, condition)]["raw_cm"] for n in names])
                    entry.update(ad.d4(clean, raw, reg_cm, draw))
                    entry["exactness"] = "exact (clean and raw scored inside the registered region from the saved predictions)"
                else:
                    entry["registered_f1_in_region"] = ad.f1_point(reg_cm)
                    if seed == "bit_seed0":
                        base_clean = args.local_results / "v3p_own_P1_clean/cm_per_image.npz"
                        base_raw = args.local_results / f"v3p_own_P2_{condition}/cm_per_image.npz"
                        why = ("the local re-derivation of the registered region did not reproduce the cloud's per-image "
                               "pixel counts for this variant/condition")
                    else:
                        base_clean = cloud / "f2_bit_seed1/results_small/v3p_bit_seed1_P1_clean/cm_per_image.npz"
                        base_raw = cloud / "f2_bit_seed1/results_small" / f"v3p_bit_seed1_P2_{condition}/cm_per_image.npz"
                        why = "bit_seed1 predictions are not available locally"
                    _, clean_c = per_original_cm(base_clean)
                    _, raw_c = per_original_cm(base_raw)
                    entry.update(ad.d4(clean_c, raw_c, reg_cm, draw))
                    entry["exactness"] = ("APPROXIMATE: clean and raw scored over the common valid area, registered inside the "
                                          f"registered area ({why})")
                per_condition[condition] = entry
            out["variants"][variant][seed] = {"tag": tag, "conditions": per_condition,
                                               "Rec_T16": per_condition["T16"]["Rec"], "Rec_R2": per_condition["R2"]["Rec"]}
        # how good is the approximation? bit_seed0 recomputed the approximate way
        approx = {}
        for condition in ("T16", "R2"):
            _, clean_c = per_original_cm(args.local_results / "v3p_own_P1_clean/cm_per_image.npz")
            _, raw_c = per_original_cm(args.local_results / f"v3p_own_P2_{condition}/cm_per_image.npz")
            _, reg_cm = per_original_cm(f4 / "results_small" / f"v3p_{TAG_OF[(variant, 'bit_seed0')]}_P2_{condition}/cm_per_image.npz")
            approx[condition] = ad.d4(clean_c, raw_c, reg_cm, draw)["Rec"]["point"]
        out["validation"][f"{variant}_bit_seed0_approximate_vs_exact_Rec"] = {
            c: {"approximate": approx[c], "exact": out["variants"][variant]["bit_seed0"]["conditions"][c]["Rec"]["point"]}
            for c in approx}
    # reproduction check against the cloud registration logs
    for variant, rows in log_rows.items():
        mismatches, compared, by_condition = 0, 0, {}
        for r in rows:
            mine = results[r["name"]][(variant, r["condition"])]["mean_error_px"]
            theirs = float(r["mean_error_px"]) if r["mean_error_px"] not in ("", None) else None
            compared += 1
            if (mine is None) != (theirs is None) or (mine is not None and abs(mine - theirs) > 1e-3):
                mismatches += 1
                by_condition[r["condition"]] = by_condition.get(r["condition"], 0) + 1
        out["validation"][f"{variant}_error_log_rows_compared"] = compared
        out["validation"][f"{variant}_error_log_mismatches"] = mismatches
        out["validation"][f"{variant}_error_log_mismatches_by_condition"] = by_condition
    out["validation"]["region_pixels_all_match"] = all(
        e["region_pixels_match_cloud_per_original"]
        for v in out["variants"].values() for s in v.values() for e in s["conditions"].values())
    out["validation"]["exact_cells_bit_seed0"] = {
        v: [c for c, e in out["variants"][v]["bit_seed0"]["conditions"].items() if e["exactness"].startswith("exact")]
        for v in VARIANTS}
    out["validation"]["reproduction_note"] = (
        "ECC reproduces the cloud exactly for translation (T) and local (L) conditions; its rotation (R) and scale (S) "
        "models differ in numerics between machines, so those cells are APPROXIMATE. ORB is not reproducible across "
        "machines (a RANSAC fit on ~5 chance inliers is chaotic), so all ORB cells are APPROXIMATE and its recovery "
        "must be read with that in mind.")
    # failure rates in both definitions and CPU time, from the cloud logs
    out["registration_logs"] = {v: ad.registration_log_summary(rows) for v, rows in log_rows.items()}
    primary = out["variants"]["ecc"]["bit_seed0"]["Rec_T16"]
    out["verdict"] = {"model": "BIT seed0 + ECC (no protection)", "Rec_T16": primary, "decision": ad.d4_verdict(primary)}
    out["descriptive"] = {"Rec_R2_ecc_seed0": out["variants"]["ecc"]["bit_seed0"]["Rec_R2"],
                          "ORB_Rec_T16_seed0": out["variants"]["orb"]["bit_seed0"]["Rec_T16"],
                          "ECC_reject_Rec_T16_seed0": out["variants"]["ecc_reject"]["bit_seed0"]["Rec_T16"],
                          "seed1_ECC_Rec_T16_approximate": out["variants"]["ecc"]["bit_seed1"]["Rec_T16"]}
    out["D5_registration_rows"] = [
        {"method": f"registration:{v}:{seed}", "Rec_T16": out["variants"][v][seed]["Rec_T16"]["point"],
         "Rec_R2": out["variants"][v][seed]["Rec_R2"]["point"], "clean_cost_points": 0.0,
         "median_cpu_seconds_T16": out["registration_logs"][v][VARIANTS[v][1]]["T16"]["median_cpu_seconds"]}
        for v in VARIANTS for seed in ("bit_seed0", "bit_seed1")]
    out["D5_note"] = "augmentation rows (AUG8, AUG16) are added when F3 results arrive"
    args.output.mkdir(parents=True)
    (args.output / "d4.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"verdict": out["verdict"]["decision"], "Rec_T16": out["verdict"]["Rec_T16"],
                      "validation": {k: v for k, v in out["validation"].items() if not k.endswith("exact_Rec")}}, indent=1))


# ----------------------------------------------------------------------------------------------- D9
D9_FIELDS = ("f1", "mean_abs_probability_difference", "hard_disagreement_fraction")


def d9(args):
    """Independent recomputation of the row differences (same row definition as the cloud's r0_diff.py)."""
    rows, missing, scope = [], [], {}
    for old_file in sorted(args.original.rglob("metrics.json")):
        rel = old_file.parent.relative_to(args.original)
        old = json.loads(old_file.read_text())
        if old.get("status") != "complete" or "rows" not in old:
            continue
        new_file = args.new / rel / "metrics.json"
        scope[str(rel)] = {"split": old.get("split"), "dataset": old.get("dataset"), "name": old.get("name"),
                           "rows": len(old["rows"])}
        if not new_file.is_file():
            missing.append(str(rel))
            continue
        new = json.loads(new_file.read_text())
        by_key = {r.get("key"): r for r in new.get("rows", [])}
        for r in old["rows"]:
            m = by_key.get(r.get("key"))
            for field in D9_FIELDS:
                if field in r:
                    rows.append((str(rel), r["key"], field, r[field] * 100,
                                 None if m is None or field not in m else m[field] * 100))
    diffs = [(d, k, f, o, n - o) for d, k, f, o, n in rows if n is not None]
    unmatched = [(d, k, f) for d, k, f, o, n in rows if n is None]
    absd = np.array([abs(x[4]) for x in diffs])
    exact_counts, count_diffs = {}, {}
    for rel in scope:
        if rel in missing:
            continue
        old_npz, new_npz = args.original / rel / "per_image_counts.npz", args.new / rel / "per_image_counts.npz"
        if old_npz.exists() and new_npz.exists():
            with np.load(old_npz) as a, np.load(new_npz) as b:
                same_keys = sorted(a.files) == sorted(b.files)
                exact_counts[rel] = bool(same_keys and all(np.array_equal(a[k], b[k]) for k in a.files))
                count_diffs[rel] = (int(max(np.abs(a[k].astype(np.int64) - b[k].astype(np.int64)).max() for k in a.files))
                                    if same_keys and all(a[k].shape == b[k].shape for k in a.files) else None)
    not_rerun = {rel: scope[rel] for rel in missing}
    out = {"decision": "D9", "registration": "事先登记增补_v3.1_D6-D9 (D9)",
           "literal_rule": "every row difference <= 0.10 points -> independently reproduced; otherwise list both and find the cause",
           "scope_note": ("Verdict limited to the TEST-set results (decision session): the 5 directories below are the teammate's "
                          "validation-split diagnostics and were not part of R0, so they were not re-run."),
           "rows_compared": int(len(diffs)), "result_dirs_compared": len({d[0] for d in diffs}),
           "max_abs_diff_points": float(absd.max()), "median_abs_diff_points": float(np.median(absd)),
           "rows_over_0.10": int((absd > 0.10).sum()), "rows_without_counterpart": len(unmatched),
           "per_field_max_abs_diff_points": {f: float(max((abs(x[4]) for x in diffs if x[2] == f), default=0.0)) for f in D9_FIELDS},
           "per_image_counts_identical_dirs": f"{sum(exact_counts.values())}/{len(exact_counts)}",
           "per_image_counts_max_abs_diff_pixels_over_dirs": max((v for v in count_diffs.values() if v is not None), default=None),
           "per_image_counts_note": "GPU/driver numerics: bit-identical counts are not expected; the row F1 differences are the criterion",
           "dirs_not_rerun": not_rerun,
           "dirs_not_rerun_reason": "validation-split diagnostics (split = val) outside the R0 scope",
           "literal_rule_met_over_all_original_dirs": bool(not unmatched and not missing and (absd <= 0.10).all()),
           "test_set_verdict": ("independently reproduced" if not unmatched and (absd <= 0.10).all() and
                                all((v["split"] in ("test", None)) for k, v in scope.items() if k not in missing)
                                else "NOT reproduced - see rows_over / rows_without_counterpart"),
           "validation_dirs_not_rerun_are_val_split": all(v["split"] == "val" or "_val" in k or "validation" in k
                                                           for k, v in not_rerun.items())}
    args.output.mkdir(parents=True)
    (args.output / "d9.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(args.output / "d9_rows.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["result_dir", "key", "field", "orig_pp", "diff_pp"])
        writer.writerows(diffs)
    print(json.dumps({k: out[k] for k in ("rows_compared", "result_dirs_compared", "max_abs_diff_points", "rows_over_0.10",
                                           "per_image_counts_identical_dirs", "test_set_verdict",
                                           "literal_rule_met_over_all_original_dirs")}, indent=1))
    print(list(not_rerun))


# ----------------------------------------------------------------------------------------------- L9
def l9(args):
    """S2Looking threshold sweep from R0's per-image counts at thresholds 0.1-0.9. Description only: no threshold is chosen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = args.r0
    dirs = sorted(p.parent for p in root.rglob("per_image_counts_thresholds.npz") if "s2looking" in p.parent.name
                  or p.parent.name == "official_external_controls")
    out = {"decision": "L9 (exploratory, description only)", "dataset": "S2Looking test (zero-shot, no target training)",
           "note": "No threshold is selected or recommended. Precision/recall/F1 pooled over all pixels of all images.",
           "thresholds": None, "models": {}}
    for d in dirs:
        label = d.name.replace("_s2looking", "").replace("v2_", "")
        meta = json.loads((d / "metrics.json").read_text())
        with np.load(d / "per_image_counts_thresholds.npz") as z, np.load(d / "per_image_counts.npz") as base:
            thresholds = z["thresholds"].tolist()
            out["thresholds"] = thresholds
            entry = {"images": int(z[z.files[1]].shape[1]), "conditions": {}}
            for key in z.files[1:]:
                if not key.endswith("_none"):
                    continue
                counts = z[key].sum(axis=1).astype(float)            # (9, 4): tn, fp, fn, tp
                tn, fp, fn, tp = counts.T
                precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
                recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=tp + fn > 0)
                f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=2 * tp + fp + fn > 0)
                at_half = base[key].sum(axis=0).astype(float)
                entry["conditions"][key] = {
                    "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
                    "predicted_positive_fraction": ((tp + fp) / counts.sum(axis=1)).tolist(),
                    "label_positive_fraction": float((tp[0] + fn[0]) / counts[0].sum()),
                    "f1_at_0.5": float(f1[thresholds.index(0.5)]),
                    "argmax_counts_equal_threshold_0.5": bool(np.array_equal(z[key][thresholds.index(0.5)].sum(axis=0), base[key].sum(axis=0))),
                    "f1_at_lowest_threshold_0.1": float(f1[0]), "recall_at_lowest_threshold_0.1": float(recall[0]),
                    "max_f1_over_thresholds_descriptive": float(f1.max()), "threshold_of_max_f1_descriptive": thresholds[int(f1.argmax())]}
        out["models"][label] = entry
    # reading aid: is the low recall a threshold issue or a no-detection issue?
    summary = {}
    for label, entry in out["models"].items():
        cond = entry["conditions"].get("B_u0_0_v0_0_none")
        if cond:
            summary[label] = {"F1@0.5": round(cond["f1_at_0.5"] * 100, 2), "recall@0.5": round(cond["recall"][4] * 100, 2),
                              "recall@0.1": round(cond["recall"][0] * 100, 2), "precision@0.1": round(cond["precision"][0] * 100, 2),
                              "max_F1": round(cond["max_f1_over_thresholds_descriptive"] * 100, 2)}
    out["summary_reference_B_zero_shift"] = summary
    args.output.mkdir(parents=True)
    (args.output / "l9.json").write_text(json.dumps(out, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for label, entry in out["models"].items():
        cond = entry["conditions"].get("B_u0_0_v0_0_none")
        if not cond:
            continue
        axes[0].plot(cond["recall"], cond["precision"], marker="o", markersize=3, label=label)
        axes[1].plot(out["thresholds"], cond["f1"], marker="o", markersize=3)
        axes[2].plot(out["thresholds"], cond["recall"], marker="o", markersize=3)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="S2Looking zero-shot, reference B, zero shift")
    axes[1].set(xlabel="Threshold on p(change)", ylabel="F1", title="F1 vs threshold")
    axes[2].set(xlabel="Threshold on p(change)", ylabel="Recall", title="Recall vs threshold")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(args.output / "l9_threshold_sweep.png", dpi=170)
    print(json.dumps(summary, indent=1))


# ----------------------------------------------------------------------------------------------- D4 / D5 exact, cloud masks
MASK_KIND = {"ecc": "main", "orb": "main", "ecc_reject": "rej"}
MASK_METHOD = {"ecc": "ecc", "orb": "orb", "ecc_reject": "ecc"}


def mask_dir(masks, variant, condition):
    return masks / MASK_KIND[variant] / condition / MASK_METHOD[variant] / condition / "valid"


def mask_worker(job):
    """Per original: clean and unregistered confusions of one model inside every variant's registered region."""
    name, data, masks, pred_root, prefix = job
    truth = np.asarray(Image.open(data / "label" / name).convert("L")) == 255
    clean_dir = pred_root / f"v3p_{prefix}_P1_clean" / "pred"
    if not clean_dir.exists():            # the clean predictions are protocol independent (verified on the confusion matrices)
        clean_dir = pred_root / f"v3p_{prefix}_P2_clean" / "pred"
    clean_pred = assemble(clean_dir, name)
    out = {}
    for condition in CONDITIONS[1:]:
        raw_pred = assemble(pred_root / f"v3p_{prefix}_P2_{condition}" / "pred", name)
        for variant in VARIANTS:
            region = np.asarray(Image.open(mask_dir(masks, variant, condition) / name).convert("L")) > 0
            out[(variant, condition)] = {"region_pixels": int(region.sum()), "clean_cm": cm_in(clean_pred, truth, region),
                                         "raw_cm": cm_in(raw_pred, truth, region)}
    return name, out


def d4_exact(args):
    cloud, f4 = args.cloud, args.cloud / "f4"
    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    if len(names) != 128:
        raise ValueError("expected 128 test originals")
    models = {"bit_seed0": (args.seed0_results, "own")}
    if args.seed1_results:
        models["bit_seed1"] = (args.seed1_results, "bit_seed1")
    per_model = {}
    for seed, (root, prefix) in models.items():
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            per_model[seed] = dict(pool.map(mask_worker, [(n, args.data, args.masks, root, prefix) for n in names], chunksize=2))
    draw = ad.bootstrap_draws()
    originals = np.array(names)
    out = {"decision": "D4 + D5 (registration part), all cells exact",
           "registration": "06 v2.0 (D4, D5), addendum 2 (rejection-rule sensitivity, two failure definitions)",
           "definition": "Rec(c) = (F1_registered - F1_raw) / (F1_clean - F1_raw); all three inside (registered valid AND common valid) "
                         "taken from the cloud's own masks (f4/reg_valid, checksummed); decision: BIT seed0 + ECC, Rec(T16) >= 0.5 and CI lower > 0",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}, "variants": {}, "not_computable": [], "validation": {}}
    px_all_ok = True
    for variant in VARIANTS:
        out["variants"][variant] = {}
        for seed in ("bit_seed0", "bit_seed1"):
            tag = TAG_OF[(variant, seed)]
            cells = {}
            for condition in CONDITIONS[1:]:
                reg_names, reg_cm = per_original_cm(f4 / "results_small" / f"v3p_{tag}_P2_{condition}" / "cm_per_image.npz")
                if not np.array_equal(reg_names, originals):
                    raise ValueError("original order differs")
                if seed not in per_model:
                    cells[condition] = {"status": "not computable: no bit_seed1 predictions available locally",
                                        "registered_f1_in_region": ad.f1_point(reg_cm)}
                    out["not_computable"].append(f"{variant}/{seed}/{condition}")
                    continue
                res = per_model[seed]
                region = np.array([res[n][(variant, condition)]["region_pixels"] for n in names])
                px_ok = bool(np.array_equal(reg_cm.sum(axis=(1, 2)), region))
                px_all_ok &= px_ok
                if not px_ok:
                    cells[condition] = {"status": "not computable: region pixel counts do not match the cloud's confusion matrices"}
                    out["not_computable"].append(f"{variant}/{seed}/{condition}")
                    continue
                clean = np.array([res[n][(variant, condition)]["clean_cm"] for n in names])
                raw = np.array([res[n][(variant, condition)]["raw_cm"] for n in names])
                cells[condition] = {"status": "exact", "region_pixels_total": int(region.sum()), **ad.d4(clean, raw, reg_cm, draw)}
            usable = {c: v for c, v in cells.items() if v["status"] == "exact"}
            out["variants"][variant][seed] = {"tag": tag, "conditions": cells,
                                               "Rec_T16": cells["T16"].get("Rec"), "Rec_R2": cells["R2"].get("Rec")}
    out["validation"] = {"region_pixels_match_cloud_confusions_all_computed_cells": px_all_ok,
                         "masks_sha256_verified_by": "valid_sha256.txt (4992/4992 OK, checked before this run)",
                         "bit_seed1_predictions_sha256_verified_by": "f2_bit_seed1/pred/p2_sha256.txt (28672/28672 OK, checked before this run)"}
    # failure rates (both definitions), rejection rate, CPU time: cloud logs
    logs = {}
    for variant, (kind, method) in VARIANTS.items():
        rows = []
        for condition in CONDITIONS[1:]:
            rows += [r for r in read_log(f4 / "reg_logs" / f"{kind}_{condition}.csv") if r["method"] == method]
        logs[variant] = ad.registration_log_summary(rows)
    out["registration_logs"] = logs
    primary = out["variants"]["ecc"]["bit_seed0"]["Rec_T16"]
    out["verdict"] = {"model": "BIT seed0 + ECC (no protection)", "Rec_T16": primary, "decision": ad.d4_verdict(primary)}
    out["descriptive"] = {"Rec_R2_ecc_seed0": out["variants"]["ecc"]["bit_seed0"]["Rec_R2"],
                          "ORB_Rec_T16_seed0": out["variants"]["orb"]["bit_seed0"]["Rec_T16"],
                          "ECC_reject_Rec_T16_seed0": out["variants"]["ecc_reject"]["bit_seed0"]["Rec_T16"]}
    out["D5_registration_rows"] = [
        {"method": f"registration:{v}:{seed}", "Rec_T16": (out["variants"][v][seed]["Rec_T16"] or {}).get("point"),
         "Rec_R2": (out["variants"][v][seed]["Rec_R2"] or {}).get("point"), "clean_cost_points": 0.0,
         "median_cpu_seconds_T16": logs[v][VARIANTS[v][1]]["T16"]["median_cpu_seconds"]}
        for v in VARIANTS for seed in ("bit_seed0", "bit_seed1")]
    out["D5_note"] = "augmentation rows (AUG8, AUG16) are added with D3"
    args.output.mkdir(parents=True)
    (args.output / "d4_exact.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"verdict": out["verdict"]["decision"], "not_computable": len(out["not_computable"]),
                      "px_ok": px_all_ok}, indent=1))
    for v in VARIANTS:
        c = out["variants"][v]["bit_seed0"]["conditions"]
        print(v, {k: (round(x["Rec"]["point"], 3) if x["status"] == "exact" and x["Rec"]["point"] is not None else x["status"][:20])
                  for k, x in c.items() if k in ("T4", "T16", "R2", "S1.02", "L8")})


def d3_evidence(args):
    """Training settings and full-image clean F1 of the augmented models, next to analyze_d's D3 output."""
    out = {"note": "evidence for D3 (analyze_d.py output in the same folder); no gate on clean F1 for augmented models",
           "models": {}}
    for tag, folder, run in (("bit_aug8_seed0", "f3_aug8", "bit_aug8_seed0"), ("bit_aug16_seed0", "f3_aug16", "bit_aug16_seed0")):
        ckpt = args.cloud / folder / "checkpoints"
        log = next(ckpt.glob("*/log.txt"))
        metrics_path = args.cloud / folder / "results" / f"test_f3_{run}" / "metrics.json"
        metrics = json.loads(metrics_path.read_text())
        out["models"][tag] = {"full_image_clean_f1": metrics["metrics"]["f1"] * 100, "net": metrics["net"],
                              "checkpoint_sha256": metrics["checkpoint_sha256"], "metrics_sha256": sha256(metrics_path),
                              "training": training_facts(log)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "d3_evidence.json").write_text(json.dumps(out, indent=2) + "\n")
    for t, m in out["models"].items():
        print(t, round(m["full_image_clean_f1"], 3), m["training"]["a_misalign"], m["training"]["max_epochs"], m["training"]["best_epoch"], m["training"]["validation_evaluations"], m["training"]["run_test_flag"])


def d5_clean(args):
    """EXPLORATORY (not registered): what ECC registration costs on clean images (A unperturbed, known displacement 0).

    cost = F1_clean(unregistered) - F1_clean(registered), both inside (registered valid AND common valid), points."""
    base = args.cloud / "f4_clean_exploratory"
    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    originals = np.array(names)
    draw = ad.bootstrap_draws()
    versions = {"ecc": ("main", "regclean_ecc"), "ecc_reject": ("rej", "regcleanrej_ecc")}
    preds = {"bit_seed0": args.local_results / "v3p_own_P1_clean" / "pred",
             "bit_seed1": args.seed1_pred / "v3p_bit_seed1_P2_clean" / "pred"}
    out = {"decision": "D5 addendum: clean-image cost of ECC registration (EXPLORATORY, not registered)",
           "why": ("D5 had assumed a clean cost of 0 for registration; the user approved measuring it. Choices made for the clean "
                   "condition: no perturbation family, so the ECC motion model is translation (as for T and L), known displacement zero."),
           "definition": "cost = F1_clean(unregistered) - F1_clean(registered), points, inside (registered valid AND common valid); "
                         "128 originals, 2000 bootstrap draws, seed 2026",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}, "versions": {}}
    masks = {}
    for version, (kind, tag_prefix) in versions.items():
        masks[version] = {n: np.asarray(Image.open(base / kind / "ecc" / "clean" / "valid" / n).convert("L")) > 0 for n in names}
        out["versions"][version] = {}
        for seed in ("bit_seed0", "bit_seed1"):
            tag = f"{tag_prefix}_{seed}"
            reg_names, reg_cm = per_original_cm(base / "small" / "results_small" / f"v3p_{tag}_P2_clean" / "cm_per_image.npz")
            if not np.array_equal(reg_names, originals):
                raise ValueError("original order differs")
            clean_cm = np.zeros((128, 2, 2), np.int64)
            for i, n in enumerate(names):
                truth = np.asarray(Image.open(args.data / "label" / n).convert("L")) == 255
                pred = assemble(preds[seed], n)
                clean_cm[i] = cm_in(pred, truth, masks[version][n])
            region = np.array([int(masks[version][n].sum()) for n in names])
            px_ok = bool(np.array_equal(reg_cm.sum(axis=(1, 2)), region))
            cost_boot = ad.f1_boot(clean_cm, draw) - ad.f1_boot(reg_cm, draw)
            out["versions"][version][seed] = {
                "region_pixels_match_cloud_confusions": px_ok, "region_pixels_total": int(region.sum()),
                "f1_clean_unregistered": ad.f1_point(clean_cm), "f1_clean_registered": ad.f1_point(reg_cm),
                "clean_cost_points": ad.f1_point(clean_cm) - ad.f1_point(reg_cm), "clean_cost_ci95": ad.interval(cost_boot)}
    # why do both versions agree to four decimals? check the rejected images one by one
    with open(base / "small" / "reg_logs_clean_exploratory" / "rej_clean.csv", newline="") as stream:
        rej_rows = list(csv.DictReader(stream))
    with open(base / "small" / "reg_logs_clean_exploratory" / "main_clean.csv", newline="") as stream:
        main_rows = {r["name"]: r for r in csv.DictReader(stream)}
    rejected = [r for r in rej_rows if r["rejected"] == "1"]
    detail = []
    for r in rejected:
        n = r["name"]
        detail.append({"name": n, "valid_pixels_main": int(masks["ecc"][n].sum()), "valid_pixels_rejection_version": int(masks["ecc_reject"][n].sum()),
                       "main_estimated_mean_error_vs_zero_px": float(main_rows[n]["mean_error_px"]) if main_rows[n]["mean_error_px"] else None})
    tile_diffs = {}
    for seed in ("bit_seed0", "bit_seed1"):
        a = np.load(base / "small" / "results_small" / f"v3p_regclean_ecc_{seed}_P2_clean" / "cm_per_image.npz")["cm"]
        b = np.load(base / "small" / "results_small" / f"v3p_regcleanrej_ecc_{seed}_P2_clean" / "cm_per_image.npz")["cm"]
        tile_diffs[seed] = {"tiles_with_different_confusion": int((a != b).any(axis=(1, 2)).sum()),
                            "tiles_with_different_fp_fn_tp": int((a[:, :, :].reshape(-1, 4)[:, 1:] != b[:, :, :].reshape(-1, 4)[:, 1:]).any(axis=1).sum())}
    ok = [r for r in rej_rows if r["rejected"] != "1"]
    identical_elsewhere = all(np.array_equal(masks["ecc"][r["name"]], masks["ecc_reject"][r["name"]]) for r in ok)
    out["rejected_images_check"] = {
        "rejected_images": len(rejected),
        "details": detail,
        "valid_area_of_rejected_images_in_main_version_as_fraction_of_full": [round(d["valid_pixels_main"] / (1024 * 1024), 4) for d in detail],
        "valid_area_of_rejected_images_in_rejection_version_as_fraction_of_full": [round(d["valid_pixels_rejection_version"] / (1024 * 1024), 4) for d in detail],
        "all_other_images_have_identical_masks_in_both_versions": bool(identical_elsewhere),
        "cloud_explanation": "the 9 rejected images are registered to almost no valid area in the main version, so they hardly count in its F1",
        "explanation_confirmed": bool(rejected and all(d["valid_pixels_main"] < 0.05 * d["valid_pixels_rejection_version"] for d in detail)),
        "actual_explanation": (
            "NOT confirmed as stated. Of the 9 rejected images, "
            f"{sum(1 for d in detail if d['main_estimated_mean_error_vs_zero_px'] is None)} are ECC non-convergence (no estimate): both versions "
            "leave them unregistered, so their masks are identical. Only the images with an estimate above 32 px differ: "
            f"{[d['name'] for d in detail if d['main_estimated_mean_error_vs_zero_px'] is not None]} - the main version warps them "
            "(valid area drops by ~3%), the rejection version keeps them unregistered. The two F1 values agree because 8 of the 9 images "
            "are treated identically and the tiles of the one differing image contain no label or prediction pixels (see "
            "tile_differences), so only true-negative counts differ."),
        "tile_differences": tile_diffs,
        "registered_f1_difference_between_versions_points": {s: out["versions"]["ecc"][s]["f1_clean_registered"] - out["versions"]["ecc_reject"][s]["f1_clean_registered"] for s in ("bit_seed0", "bit_seed1")}}
    args.output.mkdir(parents=True)
    (args.output / "d5_clean.json").write_text(json.dumps(out, indent=2) + "\n")
    for v, d in out["versions"].items():
        for s, e in d.items():
            print(v, s, "clean %.3f reg %.3f cost %.4f %s px_ok=%s" % (e["f1_clean_unregistered"], e["f1_clean_registered"], e["clean_cost_points"],
                  [round(x, 4) for x in e["clean_cost_ci95"]], e["region_pixels_match_cloud_confusions"]))
    print(json.dumps(out["rejected_images_check"], indent=1)[:1800])


def training_hours(log_path):
    seconds = [float(m) for m in re.findall(r"epoch_timing train_seconds=([\d.]+)", Path(log_path).read_text())]
    return sum(seconds) / 3600, len(seconds)


def d5(args):
    """D5 (descriptive, no verdict): accuracy and cost of augmentation vs registration at T16 and R2."""
    d3 = json.loads((args.d3 / "analysis_d.json").read_text())["D3"]
    d4 = json.loads((args.d4 / "d4_exact.json").read_text())
    cloud = args.cloud
    base_hours = {t: training_hours(next((cloud / f / "checkpoints").glob("*/log.txt")))
                  for t, f in (("bit_seed1", "f2_bit_seed1"),)}
    clean_cost = json.loads((args.clean_cost / "d5_clean.json").read_text()) if args.clean_cost else None
    rows = []
    for tag, folder in (("bit_aug8_seed0", "f3_aug8"), ("bit_aug16_seed0", "f3_aug16")):
        hours, epochs = training_hours(next((cloud / folder / "checkpoints").glob("*/log.txt")))
        r = d3[tag]["R_by_condition"]
        rows.append({"method": f"augmentation {tag}", "recovery_T16": r["T16"]["R"]["point"], "recovery_T16_ci95": r["T16"]["R"]["ci95"],
                     "recovery_R2": r["R2"]["R"]["point"], "recovery_R2_ci95": r["R2"]["R"]["ci95"],
                     "recovery_S1.02": r["S1.02"]["R"]["point"], "clean_cost_points": d3[tag]["delta_clean"],
                     "clean_cost_ci95": d3[tag]["delta_clean_ci95"], "extra_cost": f"training run of {hours:.2f} GPU-h of pure training time "
                     f"({epochs} epochs, RTX 4090; same as a baseline run, {base_hours['bit_seed1'][0]:.2f} GPU-h for bit_seed1); no inference cost",
                     "training_gpu_hours": hours, "inference_extra_seconds_per_image": 0.0})
    for variant in ("ecc", "ecc_reject", "orb"):
        v = d4["variants"][variant]["bit_seed0"]["conditions"]
        log = d4["registration_logs"][variant][VARIANTS[variant][1]]
        median_cpu = float(np.median([x["median_cpu_seconds"] for x in log.values()]))
        rows.append({"method": f"registration {variant}", "recovery_T16": v["T16"]["Rec"]["point"], "recovery_T16_ci95": v["T16"]["Rec"]["ci95"],
                     "recovery_R2": v["R2"]["Rec"]["point"], "recovery_R2_ci95": v["R2"]["Rec"]["ci95"],
                     "recovery_S1.02": v["S1.02"]["Rec"]["point"],
                     "clean_cost_points": (clean_cost["versions"][variant]["bit_seed0"]["clean_cost_points"]
                                           if clean_cost and variant in clean_cost["versions"] else "not measured"),
                     "clean_cost_ci95": clean_cost["versions"][variant]["bit_seed0"]["clean_cost_ci95"] if clean_cost and variant in clean_cost["versions"] else None,
                     "clean_cost_status": ("exploratory (measured, not registered)" if clean_cost and variant in clean_cost["versions"]
                                           else "not measured (was assumed 0 before the exploratory run)"),
                     "extra_cost": f"{median_cpu:.2f} s CPU per image per condition (median over conditions) at inference; no training cost",
                     "training_gpu_hours": 0.0, "inference_extra_seconds_per_image": median_cpu})
    out = {"decision": "D5 (descriptive, no verdict)", "registration": "06 v2.0 (D5)",
           "clean_cost_note": ("The registration clean cost used to be an ASSUMED 0. It was then measured on clean images (EXPLORATORY, not "
                               "in the registration; user-approved): ECC motion model translation (no perturbation family for clean), known "
                               "displacement zero; see analysis/formal/d5_clean/. ORB was not measured and keeps no value.")
           if clean_cost else "registration clean cost assumed 0 (not measured)",
           "clean_cost_explanation": (
               ("Clean cost = F1_clean(unregistered) - F1_clean(registered) inside (registered valid AND common valid), 128 originals, 2000 "
                "bootstrap draws, seed 2026. It is an EXPLORATORY measurement: not in the registrations, measured with the user's approval. "
                "Before it, the registration clean cost was an assumed value of 0. For the clean condition ECC uses the translation motion "
                "model (a clean image has no perturbation family) and the known displacement is 0. The ECC and ECC+rejection versions give the same "
                "F1 for a different reason than first suspected: of the 9 images rejected by the rule, 8 are ECC non-convergence (no estimate), "
                "so both versions leave them unregistered; only test_60 (estimate 41 px) differs, and only in the true-negative counts of 7 tiles. "
                "Rows shown use bit_seed0; bit_seed1 is in analysis/formal/d5_clean/d5_clean.json. ORB was not measured.")
               if clean_cost else "registration clean cost assumed 0 (not measured)"),
           "note": ("Registration clean cost: see clean_cost_explanation (exploratory measurement, previously assumed 0; ORB not measured). "
                    "Augmentation rows: R = 1 - L_aug/L_base (D3); registration rows: Rec (D4, BIT seed0, exact cells). "
                    "The two recoveries are defined against different references (mean of two baseline seeds vs the model's own clean "
                    "F1 inside the registered region) and are shown side by side for the cost discussion only. Augmented models are "
                    "single-seed: read with the seed fluctuation of the P2 T16 loss (analysis/formal/d1)."),
           "rows": rows}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "d5.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        print(r["method"], round(r["recovery_T16"], 3), round(r["recovery_R2"], 3), r["clean_cost_points"], r["extra_cost"][:70])


# ----------------------------------------------------------------------------------------------- D7 / D8 (R stack, ECC reference queries)
QUERY_A16 = "A_u16_0_v-16_0"      # reference A, +16 px common shift on the output grid: same observation as B, v = (16, 0)
QUERY_B16 = "B_u0_0_v16_0"
QUERY_A0 = "A_u0_0_v0_0"


def r2_counts(root, name):
    with np.load(Path(root) / name / "per_image_counts.npz") as z:
        return {k: np.asarray(z[k], np.int64).reshape(-1, 2, 2) for k in z.files}


def d7(args):
    root = args.r2r3
    draw = ad.bootstrap_draws()
    seeds = (2027, 2028)
    clean = {s: r2_counts(root, f"v2_canonical_clean_s{s}_fixed_observation_ecc_test") for s in seeds}
    official = r2_counts(root, "official_fixed_observation_ecc_test")

    def f1_mean_boot(sets, key):
        return np.mean([ad.f1_boot(c[key], draw) for c in sets], axis=0)

    def f1_mean_point(sets, key):
        return float(np.mean([ad.f1_point(c[key]) for c in sets]))

    def closure(sets, query, method, baseline="chrono_none"):
        keys = {m: f"{query}_{m}" for m in (method, "chrono_oracle", baseline)}
        e, o, b = (f1_mean_boot(sets, keys[m]) for m in (method, "chrono_oracle", baseline))
        pe, po, pb = (f1_mean_point(sets, keys[m]) for m in (method, "chrono_oracle", baseline))
        stat = ad.ratio_stat(e - b, o - b, pe - pb, po - pb)
        gap = o - e
        return {"F1_method": pe, "F1_oracle": po, "F1_unregistered": pb, "closure_C": stat,
                "oracle_minus_method_points": po - pe, "oracle_minus_method_ci95": ad.interval(gap)}

    primary = closure(list(clean.values()), QUERY_A16, "chrono_ecc")
    c_stat = primary["closure_C"]
    effective = c_stat["point"] is not None and c_stat["ci95"] is not None and c_stat["point"] >= 0.5 and c_stat["ci95"][0] > 0
    near_oracle = primary["oracle_minus_method_ci95"][1] <= 2.0
    out = {"decision": "D7", "registration": "事先登记增补_v3.1_D6-D9 (D7); addendum 2 (rejection rule, descriptives)",
           "rule": "clean anchors (2 seeds averaged), reference A, 16 px: C = (F1_ECC - F1_unreg) / (F1_oracle - F1_unreg); "
                   "C >= 0.5 and CI lower bound > 0 -> effective; also 'close to oracle' if the upper bound of F1_oracle - F1_ECC <= 2 points",
           "unregistered_definition": ("chrono_none: the same chronological input order as the registered variants, no registration "
                                       "(the 'none' query with swapped order is given as an alternative baseline in descriptive.closure_vs_swapped_order_baseline)"),
           "ECC_variant": "chrono_ecc: translation-only multi-scale ECC with the 32 px rejection rule (addendum 2); label-excluded mask as frozen in audit_estimators.py",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}, "query": "reference A, common shift u = (16, 0), relative v = (-16, 0) (same observed pair as reference B with v = (16, 0))",
           "primary": primary, "verdict": {"effective": bool(effective), "close_to_oracle": bool(near_oracle),
                                          "label": "effective" if effective else "ineffective", "close_to_oracle_label": "close to oracle" if near_oracle else "not close to oracle"},
           "descriptive": {}}
    d = out["descriptive"]
    sets = list(clean.values())
    d["per_seed_closure_ecc"] = {str(s): closure([clean[s]], QUERY_A16, "chrono_ecc") for s in seeds}
    d["phase_correlation_teammate"] = closure(sets, QUERY_A16, "chrono_phase")
    d["ecc_relative_diagnostic"] = {**closure(sets, QUERY_A16, "chrono_ecc_rel"),
                                    "note": "diagnostic, not deployable: the zero-shift estimate of the same pair is subtracted"}
    d["official_weights_ecc"] = closure([official], QUERY_A16, "chrono_ecc")
    d["official_weights_phase"] = closure([official], QUERY_A16, "chrono_phase")
    d["closure_vs_swapped_order_baseline"] = closure(sets, QUERY_A16, "chrono_ecc", baseline="none")
    # addendum 2 descriptives
    zero = {m: f1_mean_boot(sets, f"{QUERY_A0}_{m}") for m in ("chrono_oracle", "chrono_ecc", "chrono_ecc_rel")}
    zero_pt = {m: f1_mean_point(sets, f"{QUERY_A0}_{m}") for m in zero}
    d["native_offset_correction_cost_zero_shift_refA"] = {
        "definition": "F1_oracle - F1_ECC at zero shift, reference A (clean anchors, mean of 2 seeds)",
        "points": zero_pt["chrono_oracle"] - zero_pt["chrono_ecc"], "ci95": ad.interval(zero["chrono_oracle"] - zero["chrono_ecc"]),
        "F1_oracle": zero_pt["chrono_oracle"], "F1_ecc": zero_pt["chrono_ecc"]}
    e, r, o = (f1_mean_boot(sets, f"{QUERY_A16}_{m}") for m in ("chrono_ecc", "chrono_ecc_rel", "chrono_oracle"))
    pe, pr, po = (f1_mean_point(sets, f"{QUERY_A16}_{m}") for m in ("chrono_ecc", "chrono_ecc_rel", "chrono_oracle"))
    d["gap_decomposition_16px_refA"] = {
        "total_gap_oracle_minus_ecc": {"points": po - pe, "ci95": ad.interval(o - e)},
        "estimator_error_oracle_minus_ecc_rel": {"points": po - pr, "ci95": ad.interval(o - r)},
        "native_offset_effect_ecc_rel_minus_ecc": {"points": pr - pe, "ci95": ad.interval(r - e)},
        "note": "total = estimator error + native-offset effect (exact identity); ecc_rel is a diagnostic estimator"}
    reg = {}
    for method in ("chrono_phase", "chrono_ecc", "chrono_ecc_rel"):
        stats = []
        for s in seeds:
            data = json.loads((root / f"v2_canonical_clean_s{s}_fixed_observation_ecc_test" / "metrics.json").read_text())
            row = next(r_ for r_ in data["rows"] if r_["key"] == f"{QUERY_A16}_{method}")
            stats.append(row.get("registration"))
        reg[method] = stats
    d["registration_statistics_refA_16px_per_seed"] = reg
    args.output.mkdir(parents=True)
    (args.output / "d7.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"C": c_stat, "verdict": out["verdict"], "gap_ci": primary["oracle_minus_method_ci95"],
                      "F1": [primary["F1_unregistered"], primary["F1_method"], primary["F1_oracle"]]}, indent=1))
    print("phase C", d["phase_correlation_teammate"]["closure_C"], "ecc_rel C", d["ecc_relative_diagnostic"]["closure_C"], "official ecc C", d["official_weights_ecc"]["closure_C"])
    print(d["native_offset_correction_cost_zero_shift_refA"], d["gap_decomposition_16px_refA"])


def sensitivity(args):
    """Bonferroni sensitivity (plan v3.1, 4.4): the 8 confirmatory decisions again with 99.375 % intervals (alpha = 0.05 / 8)."""
    import pickle
    draw = ad.bootstrap_draws()
    out = {"registration": "事先登记增补_v3.1 section 4.4", "level": "99.375 % (alpha = 0.05 / 8)",
           "confirmatory_decisions": ["D1 base_seed0", "D1 bit_seed1", "D3 AUG8", "D3 AUG16", "D4", "D6 BIT seed0", "D6 BIT seed1", "D7"],
           "note": "Main report uses the registered 95 % intervals; this is a sensitivity analysis only.", "decisions": {}}
    results = {}
    for alpha, name in ((0.05, "registered_95"), (0.05 / 8, "bonferroni_99.375")):
        ad.ALPHA = alpha
        res = {}
        groups, _ = ad.load_groups([args.cloud / "f1_base_seed0/results_small", args.cloud / "f2_bit_seed1/results_small",
                                    args.cloud / "f3_aug8/results_small", args.cloud / "f3_aug16/results_small", args.local_results],
                                   ["bit_seed0", "bit_seed1", "base_seed0", "bit_aug8_seed0", "bit_aug16_seed0"], None, {"bit_seed0": "own"}) \
            if name == "registered_95" or "groups" not in results else (results["groups"], None)
        results["groups"] = groups
        for tag in ("base_seed0", "bit_seed1"):
            fs_ = ad.model_summary(groups, tag, draw, conditions=("clean", "T8", "T4"))["FS"]["T8"]
            res[f"D1 {tag}"] = {"FS_T8": fs_, "verdict": ad.d1_verdict(fs_)}
        for tag in ("bit_aug8_seed0", "bit_aug16_seed0"):
            r = ad.d3(groups, ["bit_seed0", "bit_seed1"], tag, draw)
            res[f"D3 {tag}"] = {"R_T16": r["R_by_condition"]["T16"]["R"], "delta_clean": r["delta_clean"], "verdict": r["verdict"]}
        # D4 primary from the cached per-image region confusions
        cache = pickle.loads(args.d4_cache.read_bytes())
        names = sorted(cache)
        reg_names, reg_cm = per_original_cm(args.cloud / "f4/results_small/v3p_reg_ecc_bit_seed0_P2_T16/cm_per_image.npz")
        clean = np.array([cache[n][("ecc", "T16")]["clean_cm"] for n in names])
        raw = np.array([cache[n][("ecc", "T16")]["raw_cm"] for n in names])
        d4s = ad.d4(clean, raw, reg_cm, draw)
        res["D4 ECC seed0 T16"] = {"Rec": d4s["Rec"], "verdict": ad.d4_verdict(d4s["Rec"])}
        for tag in ("bit_seed0", "bit_seed1"):
            folder = args.cloud / "b1" / "results_small"
            _, cm_a = per_original_cm(folder / f"b1_{tag}_valid_noswap" / "cm_per_image.npz")
            _, cm_b = per_original_cm(folder / f"b1_{tag}_valid_swap" / "cm_per_image.npz")
            g = ad.f1_point(cm_a) - ad.f1_point(cm_b)
            ci_ = ad.interval(ad.f1_boot(cm_a, draw) - ad.f1_boot(cm_b, draw))
            res[f"D6 {tag}"] = {"G": g, "ci": ci_, "verdict": "order-asymmetric" if g >= 5 and ci_[0] > 0 else "not order-asymmetric"}
        clean2 = [r2_counts(args.r2r3, f"v2_canonical_clean_s{s}_fixed_observation_ecc_test") for s in (2027, 2028)]
        f = lambda m, q=QUERY_A16: np.mean([ad.f1_boot(c_[f"{q}_{m}"], draw) for c_ in clean2], axis=0)
        p_ = lambda m, q=QUERY_A16: float(np.mean([ad.f1_point(c_[f"{q}_{m}"]) for c_ in clean2]))
        stat = ad.ratio_stat(f("chrono_ecc") - f("chrono_none"), f("chrono_oracle") - f("chrono_none"),
                             p_("chrono_ecc") - p_("chrono_none"), p_("chrono_oracle") - p_("chrono_none"))
        res["D7"] = {"closure_C": stat, "verdict": "effective" if stat["point"] >= 0.5 and stat["ci95"][0] > 0 else "ineffective",
                     "oracle_minus_ecc_ci": ad.interval(f("chrono_oracle") - f("chrono_ecc"))}
        out["decisions"][name] = res
    ad.ALPHA = 0.05
    reg, bon = out["decisions"]["registered_95"], out["decisions"]["bonferroni_99.375"]
    out["changed_by_bonferroni"] = [k for k in reg if reg[k]["verdict"] != bon[k]["verdict"]]
    args.output.mkdir(parents=True)
    (args.output / "sensitivity_bonferroni.json").write_text(json.dumps(out, indent=2) + "\n")
    for k in reg:
        print(k, reg[k]["verdict"], "->", bon[k]["verdict"])
    print("changed:", out["changed_by_bonferroni"])


def d7_curves(args):
    """Data for Fig. 6: same-observation query curves over the observed shift (mean of the two seeds, paired bootstrap intervals)."""
    root, draw = args.r2r3, ad.bootstrap_draws()
    seeds = (2027, 2028)
    shifts = [(0, 0), (8, 0), (6, 6), (16, 0), (24, 0)]
    sets = {"clean": [r2_counts(root, f"v2_canonical_clean_s{s}_fixed_observation_ecc_test") for s in seeds],
            "reference_balanced": [r2_counts(root, f"v2_reference_balanced_s{s}_fixed_observation_ecc_test") for s in seeds]}
    series = {"clean_swapped_order": ("clean", "none"), "clean_chronological_order": ("clean", "chrono_none"),
              "clean_phase_correlation": ("clean", "chrono_phase"), "clean_ecc": ("clean", "chrono_ecc"),
              "clean_ecc_native_offset_removed_diagnostic": ("clean", "chrono_ecc_rel"), "oracle": ("clean", "chrono_oracle"),
              "reference_balanced_swapped_order": ("reference_balanced", "none")}
    out = {"description": "same observed pair queried in the frame of B or of A; x = observed shift magnitude of A relative to B; mean over the two seeds",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}, "shifts_px": [float(np.hypot(*v)) for v in shifts],
           "shift_vectors": [list(v) for v in shifts], "queries": {"B": {}, "A": {}}}
    for ref in ("B", "A"):
        for name, (family, method) in series.items():
            pts, los, his = [], [], []
            for vx, vy in shifts:
                key = f"B_u0_0_v{vx}_{vy}_{method}" if ref == "B" else f"A_u{vx}_{vy}_v{-vx}_{-vy}_{method}"
                boot = np.mean([ad.f1_boot(c[key], draw) for c in sets[family]], axis=0)
                pts.append(float(np.mean([ad.f1_point(c[key]) for c in sets[family]])))
                lo, hi = ad.interval(boot)
                los.append(lo)
                his.append(hi)
            out["queries"][ref][name] = {"f1": pts, "ci95_low": los, "ci95_high": his, "model": family, "method_key": method}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "d7_curves.json").write_text(json.dumps(out, indent=2) + "\n")
    print({n: [round(x, 1) for x in v["f1"]] for n, v in out["queries"]["A"].items()})


def d8(args):
    root = args.r2r3
    draw = ad.bootstrap_draws()
    out = {"decision": "D8 (descriptive, no verdict)", "registration": "事先登记增补_v3.1_D6-D9 (D8)",
           "definition": "F1(reference-balanced + ECC) - F1(clean + ECC), same query, chrono_ecc (translation ECC + 32 px rejection), per seed and mean; paired bootstrap over 128 originals",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}, "queries": {}}
    for label, query in (("reference_A_16px", QUERY_A16), ("reference_B_16px", QUERY_B16), ("reference_A_zero_shift", QUERY_A0)):
        per_seed, boots, points = {}, [], []
        for s in (2027, 2028):
            rb = r2_counts(root, f"v2_reference_balanced_s{s}_fixed_observation_ecc_test")[f"{query}_chrono_ecc"]
            cl = r2_counts(root, f"v2_canonical_clean_s{s}_fixed_observation_ecc_test")[f"{query}_chrono_ecc"]
            diff = ad.f1_boot(rb, draw) - ad.f1_boot(cl, draw)
            per_seed[str(s)] = {"F1_reference_balanced_ecc": ad.f1_point(rb), "F1_clean_ecc": ad.f1_point(cl),
                                "difference_points": ad.f1_point(rb) - ad.f1_point(cl), "ci95": ad.interval(diff)}
            boots.append(diff)
            points.append(ad.f1_point(rb) - ad.f1_point(cl))
        mean_boot = np.mean(boots, axis=0)
        out["queries"][label] = {"per_seed": per_seed, "mean_of_two_seeds": {"difference_points": float(np.mean(points)), "ci95": ad.interval(mean_boot)}}
    out["note"] = ("Descriptive only. The two v2 seeds are optimization seeds fine-tuned from the same official weights, not independent "
                   "trainings; intervals are conditional on the fitted models.")
    args.output.mkdir(parents=True)
    (args.output / "d8.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v["mean_of_two_seeds"] for k, v in out["queries"].items()}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("d2")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d2)
    p = sub.add_parser("d4")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="levir_1024/test (A, B, label)")
    p.add_argument("--valid", type=Path, required=True, help="valid_v3p (common valid masks)")
    p.add_argument("--local-results", type=Path, required=True, help="validation-stage results with v3p_own_* predictions")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--primary-only", action="store_true", help="write only the main decision (exact cell)")
    p.add_argument("--cache", type=Path, help="pickle of the per-image region results (computed once, reused)")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d4)
    p = sub.add_parser("d4exact")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True, help="cloud f4/reg_valid")
    p.add_argument("--seed0-results", type=Path, required=True, help="folder with v3p_own_* predictions (BIT seed0)")
    p.add_argument("--seed1-results", type=Path, help="folder with v3p_bit_seed1_* predictions, when available")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d4_exact)
    p = sub.add_parser("d3evidence")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d3_evidence)
    p = sub.add_parser("d5")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--d3", type=Path, required=True)
    p.add_argument("--d4", type=Path, required=True)
    p.add_argument("--clean-cost", type=Path, help="folder with d5_clean.json (exploratory measurement)")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d5)
    p = sub.add_parser("d5clean")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--local-results", type=Path, required=True)
    p.add_argument("--seed1-pred", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d5_clean)
    p = sub.add_parser("d7")
    p.add_argument("--r2r3", type=Path, required=True, help="cloud r2r3/extracted")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d7)
    p = sub.add_parser("sensitivity")
    p.add_argument("--cloud", type=Path, required=True)
    p.add_argument("--r2r3", type=Path, required=True)
    p.add_argument("--local-results", type=Path, required=True)
    p.add_argument("--d4-cache", type=Path, required=True, help="pickle written by the d4 command (per-image region confusions)")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=sensitivity)
    p = sub.add_parser("d7curves")
    p.add_argument("--r2r3", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d7_curves)
    p = sub.add_parser("d8")
    p.add_argument("--r2r3", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d8)
    p = sub.add_parser("d9")
    p.add_argument("--original", type=Path, required=True, help="teammate code/results")
    p.add_argument("--new", type=Path, required=True, help="r0/extracted/results")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=d9)
    p = sub.add_parser("l9")
    p.add_argument("--r0", type=Path, required=True, help="r0/extracted/results/reference_v2")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=l9)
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
