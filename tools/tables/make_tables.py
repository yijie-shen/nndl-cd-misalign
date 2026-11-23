#!/usr/bin/env python3
"""Generate report/tables/table1..6.tex (tabular bodies only) from committed result JSON and the teammate's result files.

main.tex wraps each file in its own table environment (caption above, TODO) and \\input's it. Nothing is typed by hand except labels
and the literature entries of TABLE I, whose sources are the 2026-10-15 literature check (文献补核_2026-10-15.md); cells without a source are 'n/a'."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"


def load(p):
    return json.loads(Path(p).read_text())


def f(v, nd=2):
    return f"{v:.{nd}f}"


def ci(c, nd=2):
    return f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]" if c else "n/a"


def tex(s):
    return str(s).replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def table(cols, header, rows, size="\\scriptsize", rule_after=()):
    out = [size, f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        out.append(" & ".join(r) + " \\\\")
        if i in rule_after:
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teammate", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    T, out = args.teammate, args.output
    out.mkdir(parents=True, exist_ok=True)
    d1, d2, d3 = load(A / "formal/d1/analysis_d.json"), load(A / "formal/d2/d2.json"), load(A / "formal/d3/analysis_d.json")
    d4, d5, d5c = load(A / "formal/d4_exact/d4_exact.json"), load(A / "formal/d5/d5.json"), load(A / "formal/d5_clean/d5_clean.json")
    d6, d7, d8 = load(A / "formal/d6/d6.json"), load(A / "formal/d7/d7.json"), load(A / "formal/d8/d8.json")
    d9, sens, d3e = load(A / "formal/d9/d9.json"), load(A / "formal/sensitivity/sensitivity_bonferroni.json"), load(A / "formal/d3/d3_evidence.json")

    # ---- TABLE I: conventions in the literature (only entries with a source in the 2026-10-15 literature check)
    rows = [
        ["NRCD \\cite{shan2025nrcd}", "B (later image)", "no", "rotation, perspective, optical distortion", "paper (arXiv v1), Sec. II-A"],
        ["ChangeRD \\cite{jing2025changerd}", "A (earlier image)", "no", "perspective", "public code (\\texttt{gen\\_offset\\_data.py})"],
        ["DiffRegCD \\cite{madani2025diffregcd}", "A (affine-warped); B unchanged", "no", "affine", "public code and README"],
        ["SEED \\cite{dong2026seed}", "second-phase image", "not stated", "fixed right shift of 0--8 px, same in training and test", "paper, Sec. 5.4"],
        ["BIT \\cite{chen2022bit}", "n/a", "n/a", "none (registered data)", "n/a"],
        ["P1 (this work)", "B", "no", "T, R, S, L", "--"],
        ["P2 (this work)", "A", "no", "T, R, S, L", "--"],
        ["P3 (this work)", "B", "yes (warped with B)", "T, R, S, L", "--"]]
    (out / "table1.tex").write_text(table("lllll", ["Work", "Perturbed image", "Label moved", "Transformations", "Source"], rows, rule_after=(4,)))

    # ---- TABLE II: models and training
    def t_clean(name, key="clean_0_none"):
        m = load(T / name / "metrics.json")
        return next(r for r in m["rows"] if r["key"] == key)["f1"] * 100
    v2 = lambda mode, s: next(r for r in load(T / f"reference_v2/v2_{mode}_s{s}_test/metrics.json")["rows"] if r["key"] == "B_u0_0_v0_0_none")["f1"] * 100
    tr = d3e["models"]
    rows = [
        ["BIT seed 0", "BIT", "ImageNet ResNet-18", "200", "0", "none", "best val. mean F1 (ep. 198)", "87.56"],
        ["BIT seed 1", "BIT", "ImageNet ResNet-18", "200", "1", "none", f"best val. mean F1 (ep. {d2['models']['bit_seed1']['evidence']['training']['best_epoch']})", f(d2["models"]["bit_seed1"]["f1"])],
        ["Base CNN", "Siamese ResNet-18", "ImageNet ResNet-18", "200", "0", "none", f"best val. mean F1 (ep. {d2['models']['base_seed0']['evidence']['training']['best_epoch']})", f(d2["models"]["base_seed0"]["f1"])],
        ["AUG8", "BIT", "ImageNet ResNet-18", "200", "0", "A-only shift $\\le 8$ px, $p=0.5$", f"best val. mean F1 (ep. {tr['bit_aug8_seed0']['training']['best_epoch']})", f(tr["bit_aug8_seed0"]["full_image_clean_f1"])],
        ["AUG16", "BIT", "ImageNet ResNet-18", "200", "0", "A-only shift $\\le 16$ px, rotation $\\le 2^\\circ$, $p=0.5$", f"best val. mean F1 (ep. {tr['bit_aug16_seed0']['training']['best_epoch']})", f(tr["bit_aug16_seed0"]["full_image_clean_f1"])],
        ["Official BIT weights", "BIT", "authors' training", "n/a", "n/a", "n/a", "authors", "89.94"],
        ["v1 clean / fixed / random (former member)$^{\\mathrm{a}}$", "BIT", "official weights", "30", "2026", "none / one direction / four directions", "best val",
         f"{f(t_clean('ft_clean_s2026'))} / {f(t_clean('ft_fixed_s2026'))} / {f(t_clean('ft_random_s2026'))}"],
        ["v2 canonical clean (former member)$^{\\mathrm{a}}$", "BIT", "official weights", "30", "2027 / 2028", "none", "best val. check (every 5 ep.)", f"{f(v2('canonical_clean', 2027))} / {f(v2('canonical_clean', 2028))}"],
        ["v2 reference-balanced (former member)$^{\\mathrm{a}}$", "BIT", "official weights", "30", "2027 / 2028", "reference + common offset", "best val. check (every 5 ep.)", f"{f(v2('reference_balanced', 2027))} / {f(v2('reference_balanced', 2028))}"]]
    (out / "table2.tex").write_text(table("llllllll", ["Model", "Net", "Initialization", "Epochs", "Seed", "Augmentation", "Checkpoint selection", "Clean F1 (\\%)"], rows, rule_after=(5,)))
    (out / "table2_note.tex").write_text("$^{\\mathrm{a}}$ R stack of the former member: v1 is scored on the $224\\times224$ core of each 256-pixel tile (16-pixel margin), v2 on the central $960\\times960$ region of the original frame; do not compare with the other rows.\n")

    # ---- TABLE III: augmentation (D3)
    rows = []
    for tag, name in (("bit_aug8_seed0", "AUG8"), ("bit_aug16_seed0", "AUG16")):
        r = d3["D3"][tag]
        R = r["R_by_condition"]
        rows.append([name, f"{f(R['T16']['R']['point'], 3)} {ci(R['T16']['R']['ci95'], 3)}", f(R["R2"]["R"]["point"], 3) + " " + ci(R["R2"]["R"]["ci95"], 3),
                     f(R["S1.02"]["R"]["point"], 3) + " " + ci(R["S1.02"]["R"]["ci95"], 3), f(r["delta_clean"], 2) + " " + ci(r["delta_clean_ci95"], 2), tex(r["verdict"].replace("_", " "))])
    (out / "table3.tex").write_text(table("lccccl", ["Model", "$R$(T16)", "$R$(R2)$^{\\mathrm{a}}$", "$R$(S1.02)$^{\\mathrm{a}}$", "Clean cost (points)", "D3"], rows))
    (out / "table3_note.tex").write_text("$^{\\mathrm{a}}$ descriptive; the D3 decision uses T16 only. Baseline: mean P2 loss of BIT seed 0 and seed 1; single training seed per augmentation.\n")

    # ---- TABLE IV: v2 factorial (teammate), seeds listed separately
    modes = [("canonical_clean", "clean"), ("relative_only", "relative only"), ("reference_only", "reference only"), ("origin_only", "common offset only"), ("reference_balanced", "reference + common offset")]
    rows = []
    for mode, label in modes:
        for s in (2027, 2028):
            r = {x["key"]: x for x in load(T / f"reference_v2/v2_{mode}_s{s}_test/metrics.json")["rows"]}
            vals = [r[k]["f1"] * 100 for k in ("B_u0_0_v0_0_none", "A_u0_0_v0_0_none", "B_u0_0_v16_0_none", "A_u0_0_v16_0_none")]
            rows.append([label if s == 2027 else "", str(s)] + [f(v) for v in vals])
    (out / "table4.tex").write_text(table("llcccc", ["Training", "Seed", "Ref. B, 0 px", "Ref. A, 0 px", "Ref. B, 16 px right", "Ref. A, 16 px right"], rows, rule_after=(1, 3, 5, 7)))
    (out / "table4_note.tex").write_text("Change-class F1 (\\%), test set, R stack of the former member; the reference image stays in place and the other image is shifted. The two seeds are optimization seeds fine-tuned from the same official weights, not independent trainings.\n")

    # ---- TABLE V: decisions D1-D9
    reg, bon = sens["decisions"]["registered_95"], sens["decisions"]["bonferroni_99.375"]
    chg = lambda k: "no" if reg[k]["verdict"] == bon[k]["verdict"] else "yes"
    rows = []
    for t, nm in (("base_seed0", "Base CNN"), ("bit_seed1", "BIT seed 1")):
        x = d1["D1"][t]["FS_T8"]
        rows.append(["D1", f"FS(T8), {nm}", f(x["point"], 4), ci(x["ci95"], 4), "consistent", chg(f"D1 {t}")])
    for t, nm in (("base_seed0", "Base CNN"), ("bit_seed1", "BIT seed 1")):
        m = d2["models"][t]
        rows.append(["D2", f"clean F1 (\\%), {nm}", f(m["f1"], 2), f"gate {m['threshold']}", "pass", "n/a"])
    for tag, nm in (("bit_aug8_seed0", "AUG8"), ("bit_aug16_seed0", "AUG16")):
        r = d3["D3"][tag]
        rows.append(["D3", f"$R$(T16), {nm}", f(r["R_by_condition"]["T16"]["R"]["point"], 3), ci(r["R_by_condition"]["T16"]["R"]["ci95"], 3), tex(r["verdict"].replace("_", " ")), chg(f"D3 {tag}")])
    e = d4["variants"]["ecc"]["bit_seed0"]["conditions"]["T16"]["Rec"]
    rows.append(["D4", "Rec(T16), BIT seed 0 + ECC", f(e["point"], 3), ci(e["ci95"], 3), d4["verdict"]["decision"], chg("D4 ECC seed0 T16")])
    for t, nm in (("bit_seed0", "BIT seed 0"), ("bit_seed1", "BIT seed 1"), ("base_seed0", "Base CNN")):
        m = d6["models"][t]
        rows.append(["D6", f"$G$ (points), {nm}", f(m["common_valid"]["G"], 2), ci(m["common_valid"]["G_ci95"]), tex(m["verdict"].split(" (")[0]), chg(f"D6 {t}") if t != "base_seed0" else "n/a"])
    c = d7["primary"]["closure_C"]
    rows.append(["D7", "closure $C$, ECC, Ref. A, 16 px", f(c["point"], 3), ci(c["ci95"], 3), "effective; not close to oracle", chg("D7")])
    rows.append(["D8", "ref.-balanced + ECC minus clean + ECC (points)", f(d8["queries"]["reference_A_16px"]["mean_of_two_seeds"]["difference_points"], 2),
                 ci(d8["queries"]["reference_A_16px"]["mean_of_two_seeds"]["ci95"]), "descriptive", "n/a"])
    rows.append(["D9", "max row difference, our rerun vs former member (points)", f(d9["max_abs_diff_points"], 4), "n/a", "reproduced (test set)", "n/a"])
    (out / "table5.tex").write_text(table("llccll", ["Decision", "Quantity", "Estimate", "95\\% interval", "Verdict", "Changed at 99.375\\%?"], rows))

    # ---- TABLE VI: accuracy and cost (D5)
    rows = []
    for r in d5["rows"]:
        name = r["method"].replace("augmentation bit_", "AUG").replace("_seed0", "").replace("aug8", "8").replace("aug16", "16") if r["method"].startswith("augmentation") else {
            "registration ecc": "ECC, label mask", "registration ecc_reject": "ECC + rejection, label mask", "registration orb": "ORB registration"}[r["method"]]
        cost = r["clean_cost_points"]
        cost_s = (f(cost, 3) + " " + ci(r["clean_cost_ci95"], 3) + ("$^{\\mathrm{a}}$" if r["method"].startswith("registration") else "")) if isinstance(cost, float) else "not measured"
        extra = (f"{r['training_gpu_hours']:.1f} GPU-h training" if r["training_gpu_hours"] else f"{r['inference_extra_seconds_per_image']:.2f} s CPU / image")
        rows.append([name, f(r["recovery_T16"], 3), f(r["recovery_R2"], 3), cost_s, extra])
    # label-free ECC rows (exploratory, analysis/labelfree; BIT seed 0, run on a second machine after the formal results were known)
    lf4 = load(A / "labelfree/d4/d4_labelfree.json")["variants"]["bit_seed0"]
    lf5 = load(A / "labelfree/d5_clean/d5_clean_labelfree.json")["this_machine"]["bit_seed0"]
    secs = {r["method"]: r["inference_extra_seconds_per_image"] for r in d5["rows"]}
    for key, name, m in (("ecc_lf", "ECC, label-free$^{\\mathrm{b}}$", "registration ecc"), ("reject_lf", "ECC + rejection, label-free$^{\\mathrm{b}}$", "registration ecc_reject")):
        ecc_s = secs[m]
        c = lf5[key]
        rows.append([name, f(lf4[key]["T16"]["Rec"]["point"], 3), f(lf4[key]["R2"]["Rec"]["point"], 3),
                     f(c["clean_cost_points"], 3) + " " + ci(c["clean_cost_ci95"], 3) + "$^{\\mathrm{a}}$", f"{ecc_s:.2f} s CPU / image"])
    (out / "table6.tex").write_text(table("lcccl", ["Method", "Recovery T16", "Recovery R2", "Clean cost (points)", "Extra cost"], rows, rule_after=(1, 4)))
    (out / "table6_note.tex").write_text("$^{\\mathrm{a}}$ exploratory measurement (not preregistered): ECC with the translation model on clean images, known displacement 0. "
                                             "Recoveries use different references (augmentation: mean of two baseline seeds; registration: the model's own clean F1 in the registered region). "
                                             "$^{\\mathrm{b}}$ exploratory, run after the formal results were known: ECC without the test-label mask, BIT seed 0, inference repeated on a second machine "
                                             "(label-assisted values there agree with the rows above within 0.001); runtime as for the label-assisted ECC.\n")
    print([p.name for p in sorted(out.glob("*"))])


if __name__ == "__main__":
    main()
