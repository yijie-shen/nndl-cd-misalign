#!/usr/bin/env python3
"""EXPLORATORY: D7 / D8 statistics for the label-free chrono_ecc, with the label-assisted version computed on the same machine.

Same definitions, bootstrap (128 originals, 2000 draws, seed 2026, percentile) and statistic code as tools/formal_driver.py d7 / d8;
only the inputs differ (counts from tools/labelfree_r_stack.py instead of the cloud's per_image_counts.npz).
Also compares the machine's label-assisted numbers with the committed cloud results (analysis/formal/d7, d8; per-image counts).
"""
import argparse
import json
from pathlib import Path

import numpy as np

import analyze_d as ad

QUERY_A16, QUERY_B16, QUERY_A0 = "A_u16_0_v-16_0", "B_u0_0_v16_0", "A_u0_0_v0_0"
SEEDS = (2027, 2028)


def counts(root, variant, model):
    with np.load(Path(root) / "counts" / variant / model / "per_image_counts.npz") as z:
        return {k: np.asarray(z[k], np.int64).reshape(-1, 2, 2) for k in z.files}


def merged(root, variant, model):
    """Counts of one variant; chrono_none / chrono_oracle are shared (stored in the label-assisted run)."""
    out = dict(counts(root, "la", model))
    if variant == "lf":
        out = {k: v for k, v in out.items() if k.endswith(("chrono_none", "chrono_oracle"))}
        out.update(counts(root, "lf", model))
    return out


def analyze(root, variant, draw):
    clean = {s: merged(root, variant, f"v2_canonical_clean_s{s}") for s in SEEDS}
    balanced = {s: merged(root, variant, f"v2_reference_balanced_s{s}") for s in SEEDS}
    official = merged(root, variant, "official")
    sets = list(clean.values())

    def boot(group, key):
        return np.mean([ad.f1_boot(c[key], draw) for c in group], axis=0)

    def point(group, key):
        return float(np.mean([ad.f1_point(c[key]) for c in group]))

    def closure(group, query, method="chrono_ecc", baseline="chrono_none"):
        e, o, b = (boot(group, f"{query}_{m}") for m in (method, "chrono_oracle", baseline))
        pe, po, pb = (point(group, f"{query}_{m}") for m in (method, "chrono_oracle", baseline))
        return {"F1_method": pe, "F1_oracle": po, "F1_unregistered": pb, "closure_C": ad.ratio_stat(e - b, o - b, pe - pb, po - pb),
                "oracle_minus_method_points": po - pe, "oracle_minus_method_ci95": ad.interval(o - e)}

    out = {"variant": variant, "primary_A16_clean_anchors_mean_of_two_seeds": closure(sets, QUERY_A16)}
    out["per_seed_closure"] = {str(s): closure([clean[s]], QUERY_A16) for s in SEEDS}
    out["official_weights_A16"] = closure([official], QUERY_A16)
    zero = {m: boot(sets, f"{QUERY_A0}_{m}") for m in ("chrono_oracle", "chrono_ecc")}
    zp = {m: point(sets, f"{QUERY_A0}_{m}") for m in zero}
    out["native_offset_cost_zero_shift_refA"] = {"points": zp["chrono_oracle"] - zp["chrono_ecc"],
                                                 "ci95": ad.interval(zero["chrono_oracle"] - zero["chrono_ecc"]),
                                                 "F1_oracle": zp["chrono_oracle"], "F1_ecc": zp["chrono_ecc"]}
    e, r, o = (boot(sets, f"{QUERY_A16}_{m}") for m in ("chrono_ecc", "chrono_ecc_rel", "chrono_oracle"))
    pe, pr, po = (point(sets, f"{QUERY_A16}_{m}") for m in ("chrono_ecc", "chrono_ecc_rel", "chrono_oracle"))
    out["gap_decomposition_A16"] = {"total_oracle_minus_ecc": {"points": po - pe, "ci95": ad.interval(o - e)},
                                    "estimator_error_oracle_minus_ecc_rel": {"points": po - pr, "ci95": ad.interval(o - r)},
                                    "native_offset_effect_ecc_rel_minus_ecc": {"points": pr - pe, "ci95": ad.interval(r - e)}}
    out["ecc_rel_closure_A16"] = closure(sets, QUERY_A16, "chrono_ecc_rel")
    d8 = {}
    for label, query in (("reference_A_16px", QUERY_A16), ("reference_B_16px", QUERY_B16), ("reference_A_zero_shift", QUERY_A0)):
        per_seed, boots, points = {}, [], []
        for s in SEEDS:
            rb, cl = balanced[s][f"{query}_chrono_ecc"], clean[s][f"{query}_chrono_ecc"]
            diff = ad.f1_boot(rb, draw) - ad.f1_boot(cl, draw)
            per_seed[str(s)] = {"F1_reference_balanced_ecc": ad.f1_point(rb), "F1_clean_ecc": ad.f1_point(cl),
                                "difference_points": ad.f1_point(rb) - ad.f1_point(cl), "ci95": ad.interval(diff)}
            boots.append(diff)
            points.append(ad.f1_point(rb) - ad.f1_point(cl))
        d8[label] = {"per_seed": per_seed, "mean_of_two_seeds": {"difference_points": float(np.mean(points)),
                                                                   "ci95": ad.interval(np.mean(boots, axis=0))}}
    out["d8"] = d8
    return out


def hardware_check(root, cloud_r2r3):
    """Label-assisted counts on this machine against the cloud's per_image_counts.npz, for the keys both have."""
    report = {}
    for model in ("official", "v2_canonical_clean_s2027", "v2_canonical_clean_s2028", "v2_reference_balanced_s2027", "v2_reference_balanced_s2028"):
        mac = counts(root, "la", model)
        with np.load(Path(cloud_r2r3) / f"{model}_fixed_observation_ecc_test" / "per_image_counts.npz") as z:
            cloud = {k: np.asarray(z[k], np.int64).reshape(-1, 2, 2) for k in z.files}
        rows = {}
        for key in sorted(mac):
            if key not in cloud:
                continue
            m, c = mac[key], cloud[key]
            rows[key] = {"f1_mac": ad.f1_point(m), "f1_cloud": ad.f1_point(c), "f1_difference": ad.f1_point(m) - ad.f1_point(c),
                         "originals_with_any_count_difference": int((m != c).any(axis=(1, 2)).sum()),
                         "pixels_differing_in_classification": int(np.abs(m - c)[:, :, :].sum() // 2)}
        report[model] = rows
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True, help="folder with counts/<variant>/<model>/")
    parser.add_argument("--cloud-r2r3", type=Path, required=True, help="cloud_runs/results/r2r3/extracted")
    parser.add_argument("--cloud-d7", type=Path, required=True)
    parser.add_argument("--cloud-d8", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw = ad.bootstrap_draws()
    out = {"decision": "D7 and D8 with a label-free chrono_ecc (EXPLORATORY, run after the formal results were known)",
           "what_changed": "only the ECC exclusion mask (la = label-assisted, registered setting; lf = label-free)",
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128},
           "label_assisted_this_machine": analyze(args.work, "la", draw), "label_free_this_machine": analyze(args.work, "lf", draw),
           "cloud_label_assisted": {"d7": json.loads(args.cloud_d7.read_text()), "d8": json.loads(args.cloud_d8.read_text())},
           "hardware_check_per_key": hardware_check(args.work, args.cloud_r2r3)}
    sample = json.loads((args.work / "counts" / "la" / "v2_canonical_clean_s2027" / "metrics.json").read_text())
    out["machine"] = {k: sample[k] for k in ("device", "precision", "torch")}
    out["hardware_check_note"] = "per-key rows compare the label-assisted counts of this machine with the cloud's; chrono_none and chrono_oracle involve no ECC, so their differences are pure hardware/precision"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "d7_d8_labelfree.json").write_text(json.dumps(out, indent=2) + "\n")
    for variant in ("label_assisted_this_machine", "label_free_this_machine"):
        v = out[variant]
        p = v["primary_A16_clean_anchors_mean_of_two_seeds"]
        print(variant, "C", p["closure_C"]["point"], p["closure_C"]["ci95"], "gap", p["oracle_minus_method_points"], p["oracle_minus_method_ci95"],
              "native0", v["native_offset_cost_zero_shift_refA"]["points"])


if __name__ == "__main__":
    main()
