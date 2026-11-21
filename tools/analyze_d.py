#!/usr/bin/env python3
"""Generic offline analysis for the preregistered decisions D1-D5 (v2.0) for any model TAG.

Inputs are per-tile confusion matrices (cm_per_image.npz) in result folders named
``v3p_<TAG>_<P1|P2|P3>_<condition>``. All intervals: 128 originals, 2000 paired bootstrap draws,
seed 2026 (one draw matrix shared by every model and condition), percentile method.

Definitions (06_正式阶段事先登记_v2.0.md):
  loss      L_{m,p}(c) = F1_m(clean) - F1_{m,p}(c)          (own clean as baseline; points)
  FS        (L_P1 - L_P2) / L_P1
  D1        FS(T8) >= .5 and CI lower bound > 0 -> consistent
  D2        clean full-image F1 above a per-model threshold
  D3        R(c) = 1 - L_aug,P2(c) / L_base,P2(c), baseline = mean of the baseline seeds per draw;
            clean cost = mean(baseline clean F1) - aug clean F1
  D4        Rec(c) = (F1_reg - F1_raw) / (F1_clean - F1_raw) in registered-valid AND common-valid area
  D5        descriptive table of D3/D4 at T16 and R2
Zero denominators never raise: the statistic is reported as null with a flag.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from analyze import assemble, f1, load_cm
from make_perturb import CONDITIONS

PROTOCOLS = ("P1", "P2", "P3")
TRANSLATIONS = ("T1", "T2", "T4", "T8", "T16")
D2_THRESHOLDS = {"bit_seed1": 87.3, "base_seed0": 85.57}
EPS = 1e-9
MIN_VALID_DRAWS = 1900


# ----------------------------------------------------------------------------- bootstrap helpers
def bootstrap_draws(clusters=128, draws=2000, seed=2026):
    return np.random.default_rng(seed).integers(0, clusters, size=(draws, clusters))


def f1_point(cm):
    return float(f1(np.asarray(cm).sum(axis=0)) * 100)


def f1_boot(cm, draw):
    return f1(np.asarray(cm)[draw].sum(axis=1)) * 100


ALPHA = 0.05      # two-sided level of every interval; the Bonferroni sensitivity analysis sets 0.05 / 8 = 0.00625


def interval(values):
    return np.quantile(values, [ALPHA / 2, 1 - ALPHA / 2]).tolist()


def ratio_stat(numerator, denominator, point_num, point_den):
    """Point estimate and CI of numerator/denominator over draws; null + flag if undefined/unstable."""
    out = {"point": None, "ci95": None, "valid_bootstrap_draws": 0}
    if abs(point_den) <= EPS:
        out["flag"] = "zero_denominator"
        return out
    out["point"] = point_num / point_den
    keep = np.abs(denominator) > EPS
    out["valid_bootstrap_draws"] = int(keep.sum())
    if keep.sum() < MIN_VALID_DRAWS:
        out["flag"] = "unstable_bootstrap"
        return out
    out["ci95"] = interval(numerator[keep] / denominator[keep])
    return out


# ----------------------------------------------------------------------------- loading
def per_original(path, expected=None):
    names, originals, cm = load_cm(Path(path) / "cm_per_image.npz")
    if expected is not None and not (np.array_equal(names, expected[0]) and np.array_equal(originals, expected[1])):
        raise ValueError(f"tile identities/order differ: {path}")
    unique = np.unique(originals)
    if len(names) != 2048 or len(unique) != 128:
        raise ValueError(f"expected 2048 tiles in 128 originals: {path}")
    return names, originals, np.stack([cm[originals == name].sum(axis=0) for name in unique])


def group_path(results, tag, protocol, condition, p1_override=None, alias=None):
    """Folder of one group. `results` is a folder or a list of folders (first one that has the group wins);
    `alias` maps a TAG to the folder prefix it was stored under (e.g. bit_seed0 -> own for the validation results)."""
    if p1_override and protocol == "P1" and tag in p1_override:
        return Path(p1_override[tag]) / f"v3_{condition}"
    roots = results if isinstance(results, (list, tuple)) else [results]
    name = f"v3p_{(alias or {}).get(tag, tag)}_{protocol}_{condition}"
    for root in roots:
        if (Path(root) / name / "cm_per_image.npz").exists():
            return Path(root) / name
    return Path(roots[0]) / name


def load_groups(results, tags, p1_override=None, alias=None):
    groups, expected = {}, None
    for tag in tags:
        for protocol in PROTOCOLS:
            for condition in CONDITIONS:
                names, originals, grouped = per_original(
                    group_path(results, tag, protocol, condition, p1_override, alias), expected)
                expected = (names, originals)
                groups[(tag, protocol, condition)] = grouped
            if not np.array_equal(groups[(tag, protocol, "clean")], groups[(tag, "P1", "clean")]):
                raise ValueError(f"clean condition differs across protocols: {tag}/{protocol}")
    return groups, sorted(np.unique(expected[1]).tolist())


# ----------------------------------------------------------------------------- D1 (+ descriptive)
def model_summary(groups, tag, draw, conditions=CONDITIONS):
    clean = groups[(tag, "P1", "clean")]
    clean_b, clean_p = f1_boot(clean, draw), f1_point(clean)
    out = {"clean_f1": clean_p, "protocols": {}, "FS": {}, "L_P3_minus_L_P2": {}}
    cache = {}
    for protocol in PROTOCOLS:
        out["protocols"][protocol] = {}
        for condition in conditions:
            cm = groups[(tag, protocol, condition)]
            boot, point = f1_boot(cm, draw), f1_point(cm)
            cache[(protocol, condition)] = (boot, point)
            out["protocols"][protocol][condition] = {
                "f1": point, "f1_ci95": interval(boot), "loss": clean_p - point,
                "loss_ci95": interval(clean_b - boot)}
    for condition in conditions:
        if condition == "clean":
            continue
        (b1, p1), (b2, p2) = cache[("P1", condition)], cache[("P2", condition)]
        out["FS"][condition] = ratio_stat((clean_b - b1) - (clean_b - b2), clean_b - b1,
                                          (clean_p - p1) - (clean_p - p2), clean_p - p1)
        (b3, p3) = cache[("P3", condition)]
        out["L_P3_minus_L_P2"][condition] = {"point": p2 - p3, "ci95": interval(b2 - b3)}
    out["P2_translation_loss_onset"] = loss_onset(out["protocols"]["P2"])
    return out


def loss_onset(p2_rows):
    for condition in TRANSLATIONS:
        row = p2_rows.get(condition)
        if row and row["loss"] >= 2 and not row["loss_ci95"][0] <= 0 <= row["loss_ci95"][1]:
            return condition
    return None


def d1_verdict(fs):
    if fs is None or fs.get("point") is None or fs.get("ci95") is None:
        return "undefined"
    return "consistent" if fs["point"] >= .5 and fs["ci95"][0] > 0 else "inconsistent"


def d1_summary(verdicts):
    values = list(verdicts.values())
    if len(values) == 2 and all(v == "consistent" for v in values):
        return "RQ2 holds on both architectures and seeds"
    if "consistent" in values:
        return "holds only for: " + ", ".join(t for t, v in verdicts.items() if v == "consistent")
    return "RQ2 restricted to BIT seed0"


def seed_fluctuation(groups, tag_a, tag_b, draw):
    """Paired differences between two seeds: clean F1 and P2 loss per condition (a - b)."""
    out = {}
    ca, cb = groups[(tag_a, "P1", "clean")], groups[(tag_b, "P1", "clean")]
    boot = f1_boot(ca, draw) - f1_boot(cb, draw)
    out["clean_f1_diff"] = {"point": f1_point(ca) - f1_point(cb), "ci95": interval(boot)}
    for condition in CONDITIONS[1:]:
        la = f1_boot(ca, draw) - f1_boot(groups[(tag_a, "P2", condition)], draw)
        lb = f1_boot(cb, draw) - f1_boot(groups[(tag_b, "P2", condition)], draw)
        pa = f1_point(ca) - f1_point(groups[(tag_a, "P2", condition)])
        pb = f1_point(cb) - f1_point(groups[(tag_b, "P2", condition)])
        out[condition] = {"p2_loss_diff": pa - pb, "ci95": interval(la - lb)}
    return out


# ----------------------------------------------------------------------------- D2
def d2(full_clean_f1, tag):
    threshold = D2_THRESHOLDS.get(tag)
    if threshold is None:
        return {"threshold": None, "f1": full_clean_f1, "passed": None}
    return {"threshold": threshold, "f1": full_clean_f1, "passed": bool(full_clean_f1 >= threshold)}


# ----------------------------------------------------------------------------- D3
def recovery(base_loss, aug_loss, point_base, point_aug):
    """R = 1 - L_aug / L_base over draws; null if the baseline loss is 0."""
    if abs(point_base) <= EPS:
        return {"point": None, "ci95": None, "flag": "zero_denominator", "valid_bootstrap_draws": 0}
    keep = np.abs(base_loss) > EPS
    out = {"point": 1 - point_aug / point_base, "valid_bootstrap_draws": int(keep.sum()), "ci95": None}
    if keep.sum() < MIN_VALID_DRAWS:
        out["flag"] = "unstable_bootstrap"
        return out
    out["ci95"] = interval(1 - aug_loss[keep] / base_loss[keep])
    return out


def d3(groups, base_tags, aug_tag, draw):
    clean_base_b = np.mean([f1_boot(groups[(t, "P1", "clean")], draw) for t in base_tags], axis=0)
    clean_base_p = float(np.mean([f1_point(groups[(t, "P1", "clean")]) for t in base_tags]))
    clean_aug_b, clean_aug_p = f1_boot(groups[(aug_tag, "P1", "clean")], draw), f1_point(groups[(aug_tag, "P1", "clean")])
    delta_clean = clean_base_p - clean_aug_p
    rows = {}
    for condition in CONDITIONS[1:]:
        base_b = np.mean([f1_boot(groups[(t, "P1", "clean")], draw) - f1_boot(groups[(t, "P2", condition)], draw)
                          for t in base_tags], axis=0)
        base_p = float(np.mean([f1_point(groups[(t, "P1", "clean")]) - f1_point(groups[(t, "P2", condition)])
                                for t in base_tags]))
        aug_b = clean_aug_b - f1_boot(groups[(aug_tag, "P2", condition)], draw)
        aug_p = clean_aug_p - f1_point(groups[(aug_tag, "P2", condition)])
        rows[condition] = {"baseline_loss": base_p, "aug_loss": aug_p, "R": recovery(base_b, aug_b, base_p, aug_p)}
    r16 = rows["T16"]["R"]
    delta_ci = interval(clean_base_b - clean_aug_b)
    if r16["point"] is not None and r16["ci95"] is not None and r16["ci95"][0] > 0 and r16["point"] >= .5 and delta_clean <= .5:
        verdict = "effective"
    elif r16["point"] is not None and r16["ci95"] is not None and r16["ci95"][0] > 0 and r16["point"] >= .2 and delta_clean <= 1.0:
        verdict = "partially_effective"
    else:
        verdict = "ineffective"
    return {"baseline_tags": list(base_tags), "delta_clean": delta_clean, "delta_clean_ci95": delta_ci,
            "R_by_condition": rows, "verdict": verdict,
            "descriptive": {"R_R2": rows["R2"]["R"], "R_S1.02": rows["S1.02"]["R"]}}


# ----------------------------------------------------------------------------- D4
def region_confusion(pred_dir, labels, valid_dir, names):
    """Per-original [[tn, fp], [fn, tp]] inside valid_dir masks from saved 256-tile predictions."""
    out = np.zeros((len(names), 2, 2), np.int64)
    for i, name in enumerate(names):
        with Image.open(Path(labels) / name) as image:
            truth = np.asarray(image) == 255
        with Image.open(Path(valid_dir) / name) as image:
            valid = np.asarray(image.convert("L")) > 0
        pred = assemble(Path(pred_dir), name)
        out[i] = [[np.count_nonzero(valid & ~truth & ~pred), np.count_nonzero(valid & ~truth & pred)],
                  [np.count_nonzero(valid & truth & ~pred), np.count_nonzero(valid & truth & pred)]]
    return out


def d4(clean, raw, registered, draw):
    """clean/raw/registered: (128,2,2) confusions in the same (registered-valid AND common-valid) area."""
    cb, rb, gb = f1_boot(clean, draw), f1_boot(raw, draw), f1_boot(registered, draw)
    cp, rp, gp = f1_point(clean), f1_point(raw), f1_point(registered)
    rec = ratio_stat(gb - rb, cb - rb, gp - rp, cp - rp)
    return {"clean_f1": cp, "raw_f1": rp, "registered_f1": gp, "Rec": rec}


def d4_verdict(rec):
    if rec.get("point") is not None and rec.get("ci95") is not None and rec["point"] >= .5 and rec["ci95"][0] > 0:
        return "effective"
    return "ineffective"


def registration_log_summary(rows):
    """F4 per-image log rows (csv.DictReader) -> per (method, condition) failure rates in both definitions.

    failure          v2.0: not converged or error vs known displacement > 2 px (biased up by LEVIR's native offset)
    failure_native   addendum 2: same, against known + native displacement (rows without V7 estimate are excluded)
    """
    out = {}
    for method in sorted({r["method"] for r in rows}):
        out[method] = {}
        for condition in CONDITIONS[1:]:
            sel = [r for r in rows if r["method"] == method and r["condition"] == condition]
            if not sel:
                continue
            native = [r for r in sel if r.get("failure_native") not in ("", None)]
            out[method][condition] = {
                "images": len(sel),
                "failure_rate_v2": sum(int(r["failure"]) for r in sel) / len(sel),
                "failure_rate_native_adjusted": (sum(int(r["failure_native"]) for r in native) / len(native)) if native else None,
                "native_images": len(native),
                "non_convergence_rate": 1 - sum(int(r["converged"]) for r in sel) / len(sel),
                "rejected_rate": sum(int(r.get("rejected") or 0) for r in sel) / len(sel),
                "median_cpu_seconds": float(np.median([float(r["seconds_cpu"]) for r in sel]))}
    return out


# ----------------------------------------------------------------------------- D5
def d5_table(d3_results, d4_results):
    rows = []
    for tag, result in d3_results.items():
        rows.append({"method": f"augmentation:{tag}", "T16": result["R_by_condition"]["T16"]["R"]["point"],
                     "R2": result["R_by_condition"]["R2"]["R"]["point"], "clean_cost_points": result["delta_clean"]})
    for tag, result in d4_results.items():
        rows.append({"method": f"registration:{tag}", "T16": result.get("T16", {}).get("Rec", {}).get("point"),
                     "R2": result.get("R2", {}).get("Rec", {}).get("point"), "clean_cost_points": 0.0})
    return rows


# ----------------------------------------------------------------------------- plotting
def plot(output, displacement, path):
    tags = [t for t in output["models"]]
    fig, axes = plt.subplots(1, len(tags), figsize=(5.5 * len(tags), 4), sharey=True, squeeze=False)
    for ax, tag in zip(axes[0], tags):
        conditions = sorted(CONDITIONS, key=lambda c: displacement[c])
        x = np.asarray([displacement[c] for c in conditions])
        for protocol in PROTOCOLS:
            rows = output["models"][tag]["protocols"][protocol]
            y = np.asarray([rows[c]["f1"] for c in conditions])
            lo = np.asarray([rows[c]["f1_ci95"][0] for c in conditions])
            hi = np.asarray([rows[c]["f1_ci95"][1] for c in conditions])
            ax.plot(x, y, marker="o", markersize=3, label=protocol)
            ax.fill_between(x, lo, hi, alpha=.15)
        ax.set(title=tag, xlabel="Mean displacement in common valid area (px)", ylabel="Change-class F1 (points)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------------- CLI
def parse_pairs(items):
    return dict(item.split("=", 1) for item in (items or []))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, nargs="+", required=True,
                        help="folder(s) with v3p_<TAG>_<P>_<cond> groups (searched in order)")
    parser.add_argument("--alias", nargs="*", metavar="TAG=PREFIX", help="TAG stored under another folder prefix")
    parser.add_argument("--tags", nargs="+", required=True, help="models to summarize (D1 table, curves)")
    parser.add_argument("--p1-override", nargs="*", metavar="TAG=DIR",
                        help="P1 groups stored as DIR/v3_<cond> (e.g. the author weights from validation)")
    parser.add_argument("--d1", nargs="*", help="tags judged by D1 (default: all --tags)")
    parser.add_argument("--seed-pair", nargs=2, metavar="TAG", help="two seeds for the fluctuation descriptive")
    parser.add_argument("--d3-base", nargs="*", default=[], help="baseline tags for D3")
    parser.add_argument("--d3-aug", nargs="*", default=[], help="augmented tags for D3")
    parser.add_argument("--full-clean", nargs="*", metavar="TAG=metrics.json", help="D2 inputs (full-image clean test)")
    parser.add_argument("--d4", nargs="*", metavar="REGTAG=BASETAG",
                        help="D4: registered runs (v3p_<REGTAG>_P2_<cond> with a valid/ folder) against the base model's "
                             "P1-clean and P2 runs; needs --labels")
    parser.add_argument("--labels", type=Path, help="levir_1024/test/label (for --d4)")
    parser.add_argument("--reg-log", nargs="*", metavar="REGTAG=LOG.csv", help="F4 registration logs (both failure rates)")
    parser.add_argument("--params", type=Path, help="params dir: x axis = mean displacement; omitted: nominal index")
    parser.add_argument("--valid", type=Path, help="common valid masks (needed with --params)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    all_tags = list(dict.fromkeys(list(args.tags) + list(args.d3_base) + list(args.d3_aug)))
    groups, originals = load_groups(args.results, all_tags, parse_pairs(args.p1_override), parse_pairs(args.alias))
    draw = bootstrap_draws()
    out = {"bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128}, "models": {}, "D1": {}, "D2": {}, "D3": {}}
    for tag in args.tags:
        out["models"][tag] = model_summary(groups, tag, draw)
    for tag in (args.d1 if args.d1 is not None else args.tags):
        out["D1"][tag] = {"FS_T8": out["models"][tag]["FS"]["T8"], "verdict": d1_verdict(out["models"][tag]["FS"]["T8"]),
                          "P2_translation_loss_onset": out["models"][tag]["P2_translation_loss_onset"]}
    out["D1_summary"] = d1_summary({t: v["verdict"] for t, v in out["D1"].items()}) if len(out["D1"]) == 2 else None
    if args.seed_pair:
        out["seed_fluctuation"] = {"a": args.seed_pair[0], "b": args.seed_pair[1],
                                   **seed_fluctuation(groups, *args.seed_pair, draw)}
    for tag, path in parse_pairs(args.full_clean).items():
        value = json.loads(Path(path).read_text())["metrics"]["f1"] * 100
        out["D2"][tag] = d2(value, tag)
    for tag in args.d3_aug:
        out["D3"][tag] = d3(groups, args.d3_base, tag, draw)
    out["D4"] = {}
    if args.d4:
        if not args.labels:
            raise ValueError("--d4 needs --labels")
        names = originals
        for reg_tag, base_tag in parse_pairs(args.d4).items():
            per_condition = {}
            for condition in CONDITIONS[1:]:
                reg_dir = Path(args.results[0]) / f"v3p_{reg_tag}_P2_{condition}"
                valid = reg_dir / "valid"
                clean = region_confusion(Path(args.results[0]) / f"v3p_{base_tag}_P1_clean" / "pred", args.labels, valid, names)
                raw = region_confusion(Path(args.results[0]) / f"v3p_{base_tag}_P2_{condition}" / "pred", args.labels, valid, names)
                registered = region_confusion(reg_dir / "pred", args.labels, valid, names)
                per_condition[condition] = d4(clean, raw, registered, draw)
            out["D4"][reg_tag] = {"base": base_tag, "conditions": per_condition,
                                  "verdict_T16": d4_verdict(per_condition["T16"]["Rec"]),
                                  "descriptive_Rec_R2": per_condition["R2"]["Rec"]}
    out["D4_registration_logs"] = {}
    for reg_tag, path in parse_pairs(args.reg_log).items():
        with open(path, newline="") as stream:
            out["D4_registration_logs"][reg_tag] = registration_log_summary(list(csv.DictReader(stream)))
    out["D5"] = d5_table(out["D3"], {tag: {c: v for c, v in res["conditions"].items()} for tag, res in out["D4"].items()})
    if args.params and args.valid:
        from analyze_v3p import mean_displacement
        displacement = mean_displacement(args.params, args.valid, originals)
    else:
        displacement = {c: float(i) for i, c in enumerate(CONDITIONS)}
    out["x_axis"] = "mean_displacement_px" if args.params and args.valid else "condition_index"
    args.output.mkdir(parents=True)
    (args.output / "analysis_d.json").write_text(json.dumps(out, indent=2) + "\n")
    plot(out, displacement, args.output / "curves.png")
    print(json.dumps({"D1": out["D1"], "D1_summary": out["D1_summary"], "D3": {t: v["verdict"] for t, v in out["D3"].items()},
                      "D4": {t: v["verdict_T16"] for t, v in out["D4"].items()}}, indent=2))


if __name__ == "__main__":
    main()
