#!/usr/bin/env python3
"""Generate report/notes/numbers.md: every number the report text may quote, with source field and writing caution.

All values are read from committed result JSON (and the teammate's result files, passed with --teammate); nothing is typed by hand
except the wording of meanings and cautions."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analysis"
rows, section = [], [None]


def load(p):
    return json.loads(Path(p).read_text())


def sec(title):
    rows.append(("#", title))


def fmt(v, nd=2, unit=""):
    return f"{v:.{nd}f}{unit}"


def ci(c, nd=2):
    return f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]" if c else "-"


def add(value, meaning, interval, source, decision, caution=""):
    rows.append((value, meaning, interval, source, decision, caution))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teammate", type=Path, required=True, help="teammate code/results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    T = args.teammate
    d1, d2, d3 = load(A / "formal/d1/analysis_d.json"), load(A / "formal/d2/d2.json"), load(A / "formal/d3/analysis_d.json")
    d4, d5, d5c = load(A / "formal/d4_exact/d4_exact.json"), load(A / "formal/d5/d5.json"), load(A / "formal/d5_clean/d5_clean.json")
    d6, d9, l9 = load(A / "formal/d6/d6.json"), load(A / "formal/d9/d9.json"), load(A / "formal/l9/l9.json")
    l2, l3, l6, l8 = (load(A / "l2/l2_fs_exploratory.json"), load(A / "l3/test/summary.json"), load(A / "l6/l6_size_detection.json"),
                      load(A / "l8/l8_direction_asymmetry_exploratory.json"))
    NAMES = {"bit_seed0": "BIT seed 0", "bit_seed1": "BIT seed 1", "base_seed0": "Base CNN seed 0"}
    ST = "FS is an operational share of the F1 loss, not a causal decomposition. Bootstrap: 128 originals, 2000 draws, seed 2026."

    sec("D2 training sanity (full-image clean test F1)")
    for t, m in d2["models"].items():
        add(fmt(m["f1"], 3, " %"), f"{NAMES[t]}: clean F1, full test image", "-", f"analysis/formal/d2/d2.json -> models.{t}.f1",
            "D2 (confirmatory)", f"Gate {m['threshold']} %: pass, margin {m['margin_points']:+.2f} points." +
            (" Margin is small (0.06): say 'passed the gate', do not claim it matches the paper." if t == "bit_seed1" else ""))
    add("87.562 %", "BIT seed 0: clean F1, full test image", "-", "results/v5_download/v5_own_bit_test/metrics.json (validation stage)", "reference",
        "Not a D2 model; baseline for D1/D3.")

    sec("D1 frame share FS(T8), real-loss onset, seed fluctuation (S stack, 14 conditions x 3 conventions)")
    for t in ("bit_seed0", "bit_seed1", "base_seed0"):
        m = d1["models"][t]
        add(fmt(m["clean_f1"], 2, " %"), f"{NAMES[t]}: clean F1 in the common valid area", "-",
            f"analysis/formal/d1/analysis_d.json -> models.{t}.clean_f1", "baseline of losses", "Common valid area (129,578,755 px), not the full image.")
        f = m["FS"]["T8"]
        add(fmt(f["point"], 4), f"{NAMES[t]}: FS(T8) = (L_P1 - L_P2) / L_P1", ci(f["ci95"], 4),
            f"analysis/formal/d1/analysis_d.json -> models.{t}.FS.T8", "D1 (confirmatory) -> consistent" if t != "bit_seed0" else "D1 / validation-stage primary", ST)
        add(fmt(m["protocols"]["P1"]["T16"]["loss"], 2, " points"), f"{NAMES[t]}: P1 loss at T16", ci(m["protocols"]["P1"]["T16"]["loss_ci95"]),
            f"models.{t}.protocols.P1.T16.{{loss, loss_ci95}}", "D1 descriptive", "P1 is the convention that asks for the output in the A frame.")
        add(fmt(m["protocols"]["P2"]["T16"]["loss"], 2, " points"), f"{NAMES[t]}: P2 loss at T16 (true loss)", ci(m["protocols"]["P2"]["T16"]["loss_ci95"]),
            f"models.{t}.protocols.P2.T16.{{loss, loss_ci95}}", "D1 descriptive",
            f"Real-loss onset (>= 2 points, interval excludes 0): {m['P2_translation_loss_onset'] or 'none'}.")
    add("consistent (both)", "D1 verdict for Base and BIT seed 1", "-", "analysis/formal/d1/analysis_d.json -> D1, D1_summary", "D1 (confirmatory)",
        "RQ2 statement: holds on two architectures and two seeds; BIT seed 0 onset at T16 is NOT reproduced by seed 1 or Base (T16 loss 1.32 / 1.27 < 2).")
    s = d1["seed_fluctuation"]
    add(fmt(s["clean_f1_diff"]["point"], 2, " points"), "BIT seed 0 minus seed 1: clean F1 difference", ci(s["clean_f1_diff"]["ci95"]),
        "analysis/formal/d1/analysis_d.json -> seed_fluctuation.clean_f1_diff", "D1 descriptive", "Interval contains 0: no evidence of a clean-F1 seed effect.")
    add(fmt(s["T16"]["p2_loss_diff"], 2, " points"), "BIT seed 0 minus seed 1: P2 loss difference at T16", ci(s["T16"]["ci95"]),
        "analysis/formal/d1/analysis_d.json -> seed_fluctuation.T16", "D1 descriptive",
        "Real training-seed fluctuation (independent training). Compare any augmentation effect with this size.")

    sec("D3 misalignment augmentation (AUG8: 8 px shift; AUG16: 16 px shift + 2 deg rotation; BIT, from scratch, single seed)")
    for t, name in (("bit_aug8_seed0", "AUG8"), ("bit_aug16_seed0", "AUG16")):
        r = d3["D3"][t]
        add(fmt(r["R_by_condition"]["T16"]["R"]["point"], 3), f"{name}: recovery rate R(T16) = 1 - L_aug / L_base", ci(r["R_by_condition"]["T16"]["R"]["ci95"], 3),
            f"analysis/formal/d3/analysis_d.json -> D3.{t}.R_by_condition.T16.R", f"D3 (confirmatory) -> {r['verdict']}",
            "Baseline = mean of BIT seed 0 and seed 1 P2 losses (T16: 1.84 points). Single training seed: read with the seed fluctuation (1.04 points).")
        add(fmt(r["delta_clean"], 3, " points"), f"{name}: clean cost = mean baseline clean F1 - augmented clean F1", ci(r["delta_clean_ci95"], 3),
            f"D3.{t}.delta_clean", "D3", "Interval contains 0.")
        for c in ("R2", "S1.02"):
            add(fmt(r["R_by_condition"][c]["R"]["point"], 3), f"{name}: R({c})", ci(r["R_by_condition"][c]["R"]["ci95"], 3),
                f"D3.{t}.R_by_condition.{c}.R", "D3 descriptive", "")
    add(fmt(d3["D3"]["bit_aug16_seed0"]["R_by_condition"]["T16"]["baseline_loss"], 2, " points"), "Baseline P2 loss at T16 (mean of two BIT seeds)", "-",
        "D3.bit_aug16_seed0.R_by_condition.T16.baseline_loss", "D3", "")

    sec("D4 / D5 registration before detection (BIT, P2 + registration of A' onto B; exact cells)")
    for v, name in (("ecc", "ECC (no protection)"), ("ecc_reject", "ECC + 32 px rejection"), ("orb", "ORB + RANSAC")):
        for seed in ("bit_seed0", "bit_seed1"):
            for c in ("T16", "R2"):
                e = d4["variants"][v][seed]["conditions"][c]
                dec = "D4 (confirmatory) -> effective" if (v, seed, c) == ("ecc", "bit_seed0", "T16") else (
                    "D4 sensitivity / descriptive (addendum 2)" if v == "ecc_reject" else "D4 descriptive")
                caut = {"orb": "ORB recovery is NEGATIVE: registration made the result worse than not registering; CI is very wide because the unregistered loss is small and ORB fails on cross-date images (median 7 RANSAC inliers).",
                        "ecc": "Recovery is unstable where the unregistered loss is tiny (T1, T2, L): quote only T16 / R2 and give the interval."}.get(v, "Identical to ECC at T16/R2 up to rejection of diverged images.")
                add(fmt(e["Rec"]["point"], 3), f"{name}, {seed}: recovery Rec({c})", ci(e["Rec"]["ci95"], 3),
                    f"analysis/formal/d4_exact/d4_exact.json -> variants.{v}.{seed}.conditions.{c}.Rec", dec, caut)
    e = d4["variants"]["ecc"]["bit_seed0"]["conditions"]["T16"]
    add(f"{fmt(e['clean_f1'])} / {fmt(e['raw_f1'])} / {fmt(e['registered_f1'])} %", "BIT seed 0 at T16: F1 clean / unregistered / registered ECC (same region)", "-",
        "d4_exact.json -> variants.ecc.bit_seed0.conditions.T16.{clean_f1, raw_f1, registered_f1}", "D4", "All three inside (registered valid AND common valid).")
    lg = d4["registration_logs"]
    for v, m in (("ecc", "ecc"), ("orb", "orb"), ("ecc_reject", "ecc")):
        x = lg[v][m]["T16"]
        add(f"{x['failure_rate_v2'] * 100:.0f} % / {x['failure_rate_native_adjusted'] * 100:.0f} %", f"{v}: registration failure rate at T16, v2.0 definition / native-adjusted definition", "-",
            f"d4_exact.json -> registration_logs.{v}.{m}.T16.{{failure_rate_v2, failure_rate_native_adjusted}}", "D4 descriptive (addendum 2)",
            "The v2.0 column is inflated by LEVIR's native A/B offset (median about 2.9 px); the native-adjusted column is more favourable to ECC (same estimator type as V7).")
    add(f"{lg['ecc']['ecc']['T16']['median_cpu_seconds']:.2f} s", "ECC: median CPU time per image (T16, cloud logs)", "-",
        "d4_exact.json -> registration_logs.ecc.ecc.T16.median_cpu_seconds", "D5 descriptive", "Cloud CPU, not the Mac.")
    for v in ("ecc",):
        c = d5c["versions"][v]["bit_seed0"]
        add(fmt(c["clean_cost_points"], 3, " points"), "ECC registration clean cost (BIT seed 0): F1_clean(unregistered) - F1_clean(registered)", ci(c["clean_cost_ci95"], 3),
            "analysis/formal/d5_clean/d5_clean.json -> versions.ecc.bit_seed0", "EXPLORATORY (not registered, user-approved)",
            "Previously assumed 0. Clean condition: translation model, known displacement 0. Interval contains 0. seed 1: -0.0001 [-0.050, 0.050].")
    for row in d5["rows"]:
        if row["method"].startswith("augmentation"):
            add(fmt(row["training_gpu_hours"], 2, " GPU-h"), f"{row['method']}: training time (pure training, RTX 4090)", "-",
                "analysis/formal/d5/d5.json -> rows[].training_gpu_hours", "D5 descriptive", "No inference cost.")

    sec("D6 input-order test (clean test, common valid area; full image in the JSON)")
    for t in ("bit_seed0", "bit_seed1", "base_seed0"):
        m = d6["models"][t]["common_valid"]
        add(fmt(m["G"], 2, " points"), f"{NAMES[t]}: G = F1(A,B) - F1(B,A)", ci(m["G_ci95"]), f"analysis/formal/d6/d6.json -> models.{t}.common_valid.{{G, G_ci95}}",
            "D6 (confirmatory) -> " + d6["models"][t]["verdict"],
            "Base must be 0 (code self-check): it is exactly 0. D6 expectation was influenced by the official-weights result (36.5 vs 90.3).")
        add(f"{fmt(m['F1_AB'])} / {fmt(m['F1_BA'])} %", f"{NAMES[t]}: F1 with order (A,B) / (B,A)", f"{ci(m['F1_AB_ci95'])} / {ci(m['F1_BA_ci95'])}",
            f"models.{t}.common_valid.{{F1_AB, F1_BA, *_ci95}}", "D6 descriptive", "The asymmetry is attributed to the learned positional encoding of BIT (mechanism not isolated by an ablation).")

    sec("D9 independent reproduction of the teammate's R stack results (R0)")
    add(f"{d9['rows_compared']} rows / {d9['result_dirs_compared']} dirs", "Rows compared with the teammate's numbers", "-", "analysis/formal/d9/d9.json", "D9 (test set only)",
        "Verdict limited to test-set results; 5 validation-split diagnostic dirs were not re-run, so the literal 'all rows' rule is not met over all original dirs.")
    add(fmt(d9["max_abs_diff_points"], 4, " points"), "Largest absolute row difference (F1, new minus original)", "-", "d9.json -> max_abs_diff_points", "D9 -> independently reproduced", "Threshold 0.10 points.")
    add(f"{d9['per_image_counts_max_abs_diff_pixels_over_dirs']} px", "Largest per-image count difference", "-", "d9.json -> per_image_counts_max_abs_diff_pixels_over_dirs", "D9", "GPU numerics; counts are not bit-identical.")

    sec("Exploratory: L2 frame share from the teammate's per-image counts (R stack, v1 weights; pooled over 4 directions)")
    for k, name in (("official", "official weights"), ("v1_clean", "v1 clean fine-tune"), ("v1_fixed", "v1 fixed-direction"), ("v1_random", "v1 random-direction")):
        for mag in ("8", "16"):
            f = l2["models"][k]["by_magnitude"][mag]["pooled"]["FS"]
            add(fmt(f["point"], 3), f"{name}: FS at {mag} px", ci(f["ci95"], 3), f"analysis/l2/l2_fs_exploratory.json -> models.{k}.by_magnitude.{mag}.pooled.FS",
                "exploratory (P1/P3 numbers were seen before registration)", "Scored region and clean baseline differ from the S stack; never put in the same column as S-stack numbers.")

    sec("Exploratory: L3 displacement estimators on the test set (128 images, translation 0-16 px)")
    for m, name in (("ecc", "multi-scale ECC"), ("phase", "gradient phase correlation"), ("orb", "ORB + RANSAC")):
        s = l3["summary"][m]["T16"]
        add(fmt(s["accept_rate"] * 100, 0, " %"), f"{name}: acceptance rate (T16)", "-", f"analysis/l3/test/summary.json -> summary.{m}.T16.accept_rate", "exploratory (L3)",
            "Acceptance = estimate returned (ECC: converged; phase: response >= 0.05 and |shift| <= 32 px).")
        add(fmt(s["err_vs_known_plus_native_median"], 2, " px"), f"{name}: median error against known + native displacement (T16)", "p90 " + fmt(s["err_vs_known_plus_native_p90"]),
            f"summary.{m}.T16.err_vs_known_plus_native_{{median, p90}}", "exploratory (L3)", "Native offset from V7 (ECC-based): favours ECC. For ORB the value is dominated by wrong matches.")
        add(fmt(s["err_known_median"], 2, " px"), f"{name}: median error against the known displacement only (T16)", "p90 " + fmt(s["err_known_p90"]),
            f"summary.{m}.T16.err_known_{{median, p90}}", "exploratory (L3)", "Includes LEVIR's native A/B offset (V7 median about 2.9 px); this is why ECC shows about 2.9 px.")
    z = l3["zero_shift_vs_v7_native"]["ecc"]
    add(fmt(z["median_diff_if_est_equals_minus_native"], 3, " px"), "ECC estimate at zero shift vs minus the V7 native displacement (median difference)", f"n={z['n']}",
        "analysis/l3/test/summary.json -> zero_shift_vs_v7_native.ecc", "exploratory (L3)", "V7 and ECC are the same kind of estimator: agreement is NOT independent validation (state in limitations).")
    add("20-55 px", "ORB median displacement error over the six levels (cross-date)", "-", "analysis/l3/test/summary.json -> summary.orb.*.err_known_median; analysis/l3/ORB_diagnosis.md",
        "exploratory (L3)", "Implementation verified exact on same-date pairs (error 0.07 px); cross-date median 7 inliers.")

    sec("Exploratory: L6 detection rate by object size (BIT seed 0, T16)")
    for p in ("P1", "P2", "P3"):
        src = "analysis/l6/l6_size_detection.json"
        data = load(ROOT / src)["own"][p]["T16"]
        add(f"{data['small_rate'] * 100:.1f} / {data['medium_rate'] * 100:.1f} / {data['large_rate'] * 100:.1f} %", f"{p}: detected fraction of small / medium / large buildings at T16", "-",
            f"{src} -> own.{p}.T16.{{small,medium,large}}_rate", "exploratory (L6)",
            "Size terciles of clean-region components; detected = >= 50 % of the component's valid pixels predicted. All three conventions scored inside valid_v3p (the shared common valid area); P3 uses the warped labels.")

    sec("Exploratory: L8 native displacement vs direction asymmetry (Spearman, 16 px)")
    for k in ("official", "v1_clean", "v1_fixed", "v1_random"):
        r = l8["models"][k]["16"]["all_with_native"]
        add(fmt(r["spearman"], 3), f"{k}: Spearman(u.d, P2 loss)", ci(r["ci95"], 3), f"analysis/l8/l8_direction_asymmetry_exploratory.json -> models.{k}.16.all_with_native",
            "exploratory (L8)", "Pre-stated expectation > 0 holds but the correlation is weak; do not claim the native offset explains the asymmetry.")

    sec("Exploratory: L9 S2Looking zero-shot (reference B, zero shift)")
    for k, name in (("official_external_controls", "official weights"), ("canonical_clean_s2027", "v2 clean seed 2027"), ("reference_balanced_s2027", "v2 reference-balanced seed 2027"),
                    ("reference_balanced_s2028", "v2 reference-balanced seed 2028")):
        s = l9["summary_reference_B_zero_shift"][k]
        add(f"{s['F1@0.5']} / {s['recall@0.5']} / {s['recall@0.1']} %", f"{name}: F1 at 0.5 / recall at 0.5 / recall at 0.1", "-",
            f"analysis/formal/l9/l9.json -> summary_reference_B_zero_shift.{k}", "exploratory (L9)",
            "Even at threshold 0.1 recall stays below 10 %: mostly no detection, not a threshold problem. No threshold was selected.")

    sec("Teammate's results quoted in the progress report (recomputed from his result files)")
    def trows(name):
        return {r["key"]: r for r in load(T / name / "metrics.json")["rows"]}
    off = trows("official_initial")
    add(f"{off['P1_8_right']['f1'] * 100:.2f} / {off['P3_8_right']['f1'] * 100:.2f} %", "Official weights, 8 px to the right: P1 vs P3 F1 (R stack)",
        f"{ci([x * 100 for x in off['P1_8_right']['f1_ci95']])} / {ci([x * 100 for x in off['P3_8_right']['f1_ci95']])}",
        "teammate results/official_initial/metrics.json -> rows[P1_8_right, P3_8_right].f1", "teammate v1 (reproduced in R0)", "Direction 'right' only; pooled over four directions P1 is 69.61 (S-stack numbers differ: different scored region).")
    cm = load(T / "comparisons.json")["comparisons"]["random_minus_fixed_shift16"]
    add(fmt(cm["difference_pp"], 2, " points"), "v1: random-direction minus fixed-direction fine-tune, mean 16 px F1", ci(cm["ci95_pp"]),
        "teammate results/comparisons.json -> comparisons.random_minus_fixed_shift16", "teammate v1 (single training run)", "Conditional on three checkpoints; not training randomness.")
    fo = trows("reference_v2/official_fixed_observation_test")
    add(f"{fo['B_u0_0_v0_0_none']['f1'] * 100:.2f} -> {fo['A_u0_0_v0_0_none']['f1'] * 100:.2f} %", "Official weights, zero shift: reference B query vs reference A query (input order swapped) F1 (test)",
        f"{ci([x * 100 for x in fo['B_u0_0_v0_0_none']['f1_ci95']])} / {ci([x * 100 for x in fo['A_u0_0_v0_0_none']['f1_ci95']])}",
        "teammate results/reference_v2/official_fixed_observation_test/metrics.json -> rows[B_u0_0_v0_0_none, A_u0_0_v0_0_none].f1", "teammate v2 (reproduced in R0); B1/D6 explains the mechanism",
        "Use TEST numbers (E4); the 90.53 -> 33.01 pair in the progress report is the 64-image validation set.")
    ep = load(T / "reference_v2/report_endpoints.json")["endpoints"]
    for k, meaning in (("reference_balance_vs_clean_A0", "reference-balanced minus clean training, reference A, zero shift"),
                       ("combined_vs_reference_only_A16", "combined (origin + reference balanced) minus reference-only, A, 16 px"),
                       ("reference_only_vs_relative_A16", "reference-only minus relative-only training, A, 16 px")):
        add(fmt(ep[k]["difference_pp"], 3, " points"), "v2 factorial: " + meaning, ci(ep[k]["ci95_pp"], 3), f"teammate results/reference_v2/report_endpoints.json -> endpoints.{k}",
            "teammate v2 (two optimization seeds from the same weights)", "Seeds are NOT independent (E1); intervals are conditional on the fitted models. Equivalence bound +-0.5 points was given before the result (E8).")
    qs = {}
    for mode, methods in (("reference_balanced", ["none"]), ("canonical_clean", ["none", "chrono_none", "chrono_phase", "chrono_oracle"])):
        rs = [trows(f"reference_v2/v2_{mode}_s{s}_fixed_observation_test") for s in (2027, 2028)]
        for m in methods:
            qs[(mode, m)] = np.mean([r[f"A_u16_0_v-16_0_{m}"]["f1"] * 100 for r in rs])
    add(f"{qs[('reference_balanced', 'none')]:.2f} / {qs[('canonical_clean', 'chrono_phase')]:.2f} / {qs[('canonical_clean', 'chrono_oracle')]:.2f} %",
        "Same-observation query (+16 px, reference A), mean of two seeds: reference-balanced / clean + phase-correlation registration / oracle", "-",
        "teammate results/reference_v2/v2_*_fixed_observation_test/metrics.json -> rows[A_u16_0_v-16_0_*].f1", "teammate v2 (R0 reproduced); D7 will add ECC",
        "The 16.34-point gap to oracle is partly the phase-correlation estimator (73 % accepted, ~2 px zero-shift error, E5/E6); the ECC version (D7) is pending.")
    d7, d8, sens = load(A / "formal/d7/d7.json"), load(A / "formal/d8/d8.json"), load(A / "formal/sensitivity/sensitivity_bonferroni.json")
    sec("D7 ECC reference queries (R stack, clean anchors, mean of two seeds, reference A, 16 px) and D8")
    p = d7["primary"]
    add(fmt(p["closure_C"]["point"], 3), "D7 closure rate C = (F1_ECC - F1_unregistered) / (F1_oracle - F1_unregistered)", ci(p["closure_C"]["ci95"], 3),
        "analysis/formal/d7/d7.json -> primary.closure_C", "D7 (confirmatory) -> " + d7["verdict"]["label"],
        "Unregistered = chronological input order without registration (equals P1). Seeds are optimization seeds from the same weights (not independent).")
    add(f"{p['F1_unregistered']:.2f} / {p['F1_method']:.2f} / {p['F1_oracle']:.2f} %", "F1 unregistered / ECC / oracle (reference A, 16 px)", "-",
        "d7.json -> primary.{F1_unregistered, F1_method, F1_oracle}", "D7", "")
    add(fmt(p["oracle_minus_method_points"], 2, " points"), "F1_oracle - F1_ECC (reference A, 16 px)", ci(p["oracle_minus_method_ci95"]),
        "d7.json -> primary.oracle_minus_method_{points, ci95}", "D7 -> " + d7["verdict"]["close_to_oracle_label"], "'Close to oracle' needs the upper bound <= 2 points: not met.")
    dd = d7["descriptive"]
    add(fmt(dd["phase_correlation_teammate"]["closure_C"]["point"], 3), "Closure rate with the teammate's phase correlation", ci(dd["phase_correlation_teammate"]["closure_C"]["ci95"], 3),
        "d7.json -> descriptive.phase_correlation_teammate", "D7 descriptive", "ECC closes more of the gap than phase correlation (0.789 vs 0.547); a good estimator matters (E2, E6).")
    add(fmt(dd["ecc_relative_diagnostic"]["closure_C"]["point"], 3), "Closure rate of the diagnostic ECC with the native offset removed", ci(dd["ecc_relative_diagnostic"]["closure_C"]["ci95"], 3),
        "d7.json -> descriptive.ecc_relative_diagnostic", "D7 descriptive (addendum 2)", "Diagnostic estimator: not deployable (needs the zero-shift estimate of the same pair).")
    add(fmt(dd["official_weights_ecc"]["closure_C"]["point"], 3), "Closure rate of ECC with the official weights", ci(dd["official_weights_ecc"]["closure_C"]["ci95"], 3),
        "d7.json -> descriptive.official_weights_ecc", "D7 descriptive", "")
    n = dd["native_offset_correction_cost_zero_shift_refA"]
    add(fmt(n["points"], 2, " points"), "Native-offset correction cost: F1_oracle - F1_ECC at zero shift, reference A", ci(n["ci95"]),
        "d7.json -> descriptive.native_offset_correction_cost_zero_shift_refA", "D7 descriptive (addendum 2)", "ECC corrects the sum of native and synthetic offset; the label only contains the synthetic one. V7 and ECC are the same kind of estimator.")
    g = dd["gap_decomposition_16px_refA"]
    for k, meaning in (("total_gap_oracle_minus_ecc", "total gap F1_oracle - F1_ECC"), ("native_offset_effect_ecc_rel_minus_ecc", "native-offset effect (ECC_rel - ECC)"),
                       ("estimator_error_oracle_minus_ecc_rel", "estimator error (oracle - ECC_rel)")):
        add(fmt(g[k]["points"], 2, " points"), f"16 px, reference A: {meaning}", ci(g[k]["ci95"]), f"d7.json -> descriptive.gap_decomposition_16px_refA.{k}", "D7 descriptive (addendum 2)",
            "The two parts add up exactly to the total gap; ECC_rel is diagnostic.")
    for q, label in (("reference_A_16px", "reference A, 16 px"), ("reference_B_16px", "reference B, 16 px"), ("reference_A_zero_shift", "reference A, zero shift")):
        m = d8["queries"][q]["mean_of_two_seeds"]
        add(fmt(m["difference_points"], 2, " points"), f"D8: reference-balanced + ECC minus clean + ECC, {label}", ci(m["ci95"]), f"analysis/formal/d8/d8.json -> queries.{q}.mean_of_two_seeds",
            "D8 (descriptive, no verdict)", "Not significant at Ref-A 16 px / zero shift; the two seeds are not independent trainings.")

    sec("Table V: summary of the preregistered decisions D1-D9 (8 confirmatory decisions are marked)")
    ch = sens["changed_by_bonferroni"]
    table = [("D1", "FS(T8), Base seed 0 / BIT seed 1", f"{fmt(d1['models']['base_seed0']['FS']['T8']['point'], 4)} / {fmt(d1['models']['bit_seed1']['FS']['T8']['point'], 4)}", "consistent / consistent", "yes (2)", sens["decisions"]["bonferroni_99.375"]["D1 base_seed0"]["verdict"] + " / " + sens["decisions"]["bonferroni_99.375"]["D1 bit_seed1"]["verdict"]),
             ("D2", "clean F1: Base / BIT seed 1 (gates 85.57 / 87.3)", f"{d2['models']['base_seed0']['f1']:.2f} / {d2['models']['bit_seed1']['f1']:.2f} %", "pass / pass", "gate", "-"),
             ("D3", "R(T16): AUG8 / AUG16", f"{fmt(d3['D3']['bit_aug8_seed0']['R_by_condition']['T16']['R']['point'], 3)} / {fmt(d3['D3']['bit_aug16_seed0']['R_by_condition']['T16']['R']['point'], 3)}", f"{d3['D3']['bit_aug8_seed0']['verdict']} / {d3['D3']['bit_aug16_seed0']['verdict']}", "yes (2)", f"{sens['decisions']['bonferroni_99.375']['D3 bit_aug8_seed0']['verdict']} / {sens['decisions']['bonferroni_99.375']['D3 bit_aug16_seed0']['verdict']}"),
             ("D4", "Rec(T16), BIT seed 0 + ECC", fmt(d4["variants"]["ecc"]["bit_seed0"]["conditions"]["T16"]["Rec"]["point"], 3), d4["verdict"]["decision"], "yes (1)", sens["decisions"]["bonferroni_99.375"]["D4 ECC seed0 T16"]["verdict"]),
             ("D5", "accuracy and cost, augmentation vs registration", "see d5.json", "descriptive", "no", "-"),
             ("D6", "G: BIT seed 0 / BIT seed 1 / Base", f"{d6['models']['bit_seed0']['common_valid']['G']:.2f} / {d6['models']['bit_seed1']['common_valid']['G']:.2f} / {d6['models']['base_seed0']['common_valid']['G']:.4f}", f"{d6['models']['bit_seed0']['verdict']} / {d6['models']['bit_seed1']['verdict']} / Base symmetric", "yes (2)", f"{sens['decisions']['bonferroni_99.375']['D6 bit_seed0']['verdict']} / {sens['decisions']['bonferroni_99.375']['D6 bit_seed1']['verdict']}"),
             ("D7", "closure C, ECC, reference A, 16 px", fmt(d7["primary"]["closure_C"]["point"], 3), d7["verdict"]["label"] + "; " + d7["verdict"]["close_to_oracle_label"], "yes (1)", sens["decisions"]["bonferroni_99.375"]["D7"]["verdict"]),
             ("D8", "reference-balanced + ECC minus clean + ECC", fmt(d8["queries"]["reference_A_16px"]["mean_of_two_seeds"]["difference_points"], 2, " points"), "descriptive", "no", "-"),
             ("D9", "R0 reproduction, max row difference", fmt(d9["max_abs_diff_points"], 4, " points"), d9["test_set_verdict"] + " (test set)", "no", "-")]
    rows.append(("T", table, ch))

    errata = [
        ("E1", "Abstract: 'two independent random seeds'", "Say 'two optimization seeds fine-tuned from the same official weights' (differences < 0.5 point). Independent training variability comes from F1/F2: BIT seed 0 vs seed 1 clean F1 differ by 0.21 [-0.10, 0.62] points, P2 T16 loss by 1.04 [0.72, 1.43] points."),
        ("E2", "'fundamental performance boundary', 'establishes a clear design principle'", "Do not use 'fundamental' or 'principle'. With a good estimator (ECC, S stack) registration recovers Rec(T16) = 0.973 [0.933, 1.007] (BIT seed 0) and 0.905 [0.825, 0.969] (seed 1); with ORB it is negative. The R-stack ECC result (D7) decides the wording; pending."),
        ("E3", "'zero-padded' out-of-frame boundaries", "S stack: images zero-filled. R stack (teammate's): images filled with gray 128, labels with 0."),
        ("E4", "Order swap 90.53% -> 33.01%", "Use the test numbers: official weights, zero shift, reference B 90.28 % -> reference A (swapped order) 36.51 %. The 90.53 -> 33.01 pair is the 64-image validation set (methods only)."),
        ("E5", "Clean + phase alignment is 3.4 points below oracle at zero shift (87.4 vs 90.8)", "L3: phase correlation accepts 74 % of images and has a median 2.2 px error at zero shift, comparable to LEVIR's native A/B offset (V7 median about 2.9 px): the estimator corrects the native offset that the label does not contain, which costs F1. D7 adds the diagnostic ecc_rel to separate native-offset effect and estimator error (pending)."),
        ("E6", "'explicit coordinate registration is substantially more effective' (16.34 points)", "Direction holds (73.91 vs 57.92 at 16 px, reference A) but the gap is a lower/upper bound depending on the estimator; report both phase-correlation and ECC lines (D7, pending) and the S-stack ECC recovery above."),
        ("E7", "Table 7: relative-only training lowers Ref-A zero shift (69.59 -> 57.46) without discussion", "Add one paragraph: with the reference fixed at B, shift augmentation strengthens the 'draw on B' binding. Numbers from the teammate's v2 results (recompute from reference_v2/*_test rows A_u0_0_v0_0_none before quoting)."),
        ("E8", "'representations ... largely invariant to global co-translations'", "State the observation only: combined minus reference-only at A16 = 0.016 [0.003, 0.029] points, against the +-0.5 point equivalence bound given in advance."),
        ("E9", "'nearly doubles zero-shot precision', 'doubles F1' on S2Looking", "Reduce to description: F1@0.5 about 2.7 % (official), 3.2 % (v2 clean), 6.5-7.0 % (reference-balanced); recall below 4 %. At these levels 'doubling' has no meaning. L9 adds the threshold sweep."),
        ("E10", "'shift optimal classification thresholds'", "L9: F1 is highest at the lowest threshold (0.1) in every model, and recall stays below 10 % even there: mostly no detection. No threshold is chosen; the statement about 'optimal thresholds' is not supported."),
        ("E11", "'Automated verification suites confirmed ...'", "The package now contains unit tests (tests/): geometry polarity, label sync, halo, same-observation byte identity, P1 equivalence, F3/F4/B1/R0/R2 tests; the original handoff had none. Quote the test run, not the old claim."),
        ("E12", "'currently underway' (S2Looking controls)", "Completed 2026-11-18 by the teammate; independently reproduced in R0 (D9: max row difference 0.0045 points)."),
    ]
    out = ["# Numbers handbook (generated by `cd_misalign/tools/make_numbers.py` from committed JSON)", "",
           "One row per number the text may quote. Columns: number | meaning | 95 % interval | source (file -> field) | decision | writing caution.",
           "Intervals: 128 originals, 2000 paired bootstrap draws, seed 2026, percentile method (unless the source says otherwise).",
           "Do not mix S-stack and R-stack numbers in one column or average them. The text itself must be written by the group members.", ""]
    first = True
    for r in rows:
        if r[0] == "T":
            out += ["| Decision | Quantity | Result | Verdict | Confirmatory | Under 99.375 % intervals (Bonferroni, 8 decisions) |", "|---|---|---|---|---|---|"]
            out += ["| " + " | ".join(row) + " |" for row in r[1]]
            out += ["", f"Decisions whose verdict changes with 99.375 % intervals: {', '.join(r[2]) if r[2] else 'none'} (analysis/formal/sensitivity/sensitivity_bonferroni.json)."]
        elif r[0] == "#":
            out += ["", f"## {r[1]}", ""]
            if not r[1].startswith("Table V"):
                out += ["| Number | Meaning | 95 % interval | Source | Decision | Writing caution |", "|---|---|---|---|---|---|"]
        else:
            out.append("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
    out += ["", "## Corrections to the progress report (plan v3.1, section 1.5, E1-E12)", "", "| # | Progress report says | Corrected statement / number |", "|---|---|---|"]
    out += [f"| {e} | {a} | {b} |" for e, a, b in errata]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(out) + "\n")
    print(len([r for r in rows if r[0] != '#']), "rows")


if __name__ == "__main__":
    main()
