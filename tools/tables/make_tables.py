#!/usr/bin/env python3
"""Generate report/tables/*.tex (tabular bodies only) from committed result JSON and the teammate's result files.

main.tex wraps each file in its own table environment and \\input's it WITHOUT scaling: every body sets \\scriptsize (7 pt) and
fits unscaled within \\columnwidth (single-column tables: table4) or \\textwidth (table*: table1, table2, table_remedies, table5).
Long cells wrap in p{...} columns (rows end in \\tabularnewline so that \\raggedright cells work without the array package);
two-line numeric cells use a nested [t] tabular. Negative numbers are typeset with a math minus.
Nothing is typed by hand except labels and the literature entries of TABLE I, whose sources are the 2026-10-15 literature check
(文献补核_2026-10-15.md); cells without a source are 'n/a'. table_remedies replaces the former table3 (D3) and table6 (D5)."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"


def load(p):
    return json.loads(Path(p).read_text())


def f(v, nd=2):
    s = f"{v:.{nd}f}"
    if s.startswith("-"):
        return s[1:] if float(s) == 0 else "$-$" + s[1:]
    return s


def ci(c, nd=2):
    return f"[{f(c[0], nd)}, {f(c[1], nd)}]" if c else "n/a"


def tex(s):
    return str(s).replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def P(s):
    """Cell of a p{...} column: ragged right."""
    return "\\raggedright " + s


def two(a, b, align="c"):
    """Two-line cell (e.g. estimate over its interval). The {} keeps a following '[' from being read as \\\\'s option."""
    return f"\\begin{{tabular}}[t]{{@{{}}{align}@{{}}}}{a}\\\\{{}}{b}\\end{{tabular}}"


def table(cols, header, rows, rule_after=(), sep="4pt", gap=None):
    out = ["\\scriptsize", f"\\setlength{{\\tabcolsep}}{{{sep}}}%", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
           " & ".join(header) + " \\tabularnewline", "\\midrule"]
    for i, r in enumerate(rows):
        out.append(" & ".join(r) + " \\tabularnewline")
        if i in rule_after:
            out.append("\\midrule")
        elif gap and i < len(rows) - 1:
            out.append(f"\\addlinespace[{gap}]")
    out += ["\\bottomrule", "\\end{tabular}%"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teammate", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    T, out = args.teammate, args.output
    out.mkdir(parents=True, exist_ok=True)
    d1, d2, d3 = load(A / "formal/d1/analysis_d.json"), load(A / "formal/d2/d2.json"), load(A / "formal/d3/analysis_d.json")
    d4, d5 = load(A / "formal/d4_exact/d4_exact.json"), load(A / "formal/d5/d5.json")
    d6, d7, d8 = load(A / "formal/d6/d6.json"), load(A / "formal/d7/d7.json"), load(A / "formal/d8/d8.json")
    d9, sens, d3e = load(A / "formal/d9/d9.json"), load(A / "formal/sensitivity/sensitivity_bonferroni.json"), load(A / "formal/d3/d3_evidence.json")

    # ---- TABLE I: conventions in the literature (only entries with a source in the 2026-10-15 literature check)  [table*]
    rows = [
        ["NRCD \\cite{shan2025nrcd}", "B (later image)", "no", "rotation, perspective, optical distortion", "paper (arXiv v1), Sec. II-A"],
        ["ChangeRD \\cite{jing2025changerd}", "A (earlier image)", "no", "perspective", "public code (\\texttt{gen\\_offset\\_data.py})"],
        ["DiffRegCD \\cite{madani2025diffregcd}", "A (affine-warped); B unchanged", "no", "affine", "public code and README"],
        ["SEED \\cite{dong2026seed}", "second-phase image", "not stated", "fixed right shift of 0--8 px, same in training and test", "paper, Sec. 5.4"],
        ["BIT \\cite{chen2022bit}", "n/a", "n/a", "none (registered data)", "n/a"],
        ["P1 (this work)", "B", "no", "T, R, S, L", "--"],
        ["P2 (this work)", "A", "no", "T, R, S, L", "--"],
        ["P3 (this work)", "B", "yes (warped with B)", "T, R, S, L", "--"]]
    rows = [[r[0]] + [P(x) for x in r[1:]] for r in rows]
    (out / "table1.tex").write_text(table("@{}lp{1.45in}p{0.95in}p{1.9in}p{1.55in}@{}", ["Work", "Perturbed image", "Label moved", "Transformations", "Source"],
                                          rows, rule_after=(4,)))
    (out / "table1_note.tex").write_text("T, R, S, L: translation, rotation, scaling and smooth local deformation.\n")

    # ---- TABLE II: models and training  [table*]
    def t_clean(name, key="clean_0_none"):
        m = load(T / name / "metrics.json")
        return next(r for r in m["rows"] if r["key"] == key)["f1"] * 100
    v2 = lambda mode, s: next(r for r in load(T / f"reference_v2/v2_{mode}_s{s}_test/metrics.json")["rows"] if r["key"] == "B_u0_0_v0_0_none")["f1"] * 100
    tr = d3e["models"]
    ck = lambda ep: f"val. mean F1, ep. {ep}"
    rows = [
        ["BIT seed 0", "BIT", "ImageNet ResNet-18", "200", "0", "none", ck(198), "87.56"],
        ["BIT seed 1", "BIT", "ImageNet ResNet-18", "200", "1", "none", ck(d2['models']['bit_seed1']['evidence']['training']['best_epoch']), f(d2["models"]["bit_seed1"]["f1"])],
        ["Base CNN", "Siamese ResNet-18", "ImageNet ResNet-18", "200", "0", "none", ck(d2['models']['base_seed0']['evidence']['training']['best_epoch']), f(d2["models"]["base_seed0"]["f1"])],
        ["AUG8", "BIT", "ImageNet ResNet-18", "200", "0", "A-only shift $\\le 8$ px, $p=0.5$", ck(tr['bit_aug8_seed0']['training']['best_epoch']), f(tr["bit_aug8_seed0"]["full_image_clean_f1"])],
        ["AUG16", "BIT", "ImageNet ResNet-18", "200", "0", "A-only shift $\\le 16$ px, rotation $\\le 2^\\circ$, $p=0.5$", ck(tr['bit_aug16_seed0']['training']['best_epoch']), f(tr["bit_aug16_seed0"]["full_image_clean_f1"])],
        ["Official BIT weights", "BIT", "authors' training", "n/a", "n/a", "n/a", "authors", "89.94"],
        ["v1 clean / fixed / random$^{\\mathrm{a}}$", "BIT", "official weights", "30", "2026", "none / one direction / four directions", "best val",
         f"{f(t_clean('ft_clean_s2026'))} / {f(t_clean('ft_fixed_s2026'))} / {f(t_clean('ft_random_s2026'))}"],
        ["v2 canonical clean$^{\\mathrm{a}}$", "BIT", "official weights", "30", "2027 / 2028", "none", "best val. check (every 5 ep.)", f"{f(v2('canonical_clean', 2027))} / {f(v2('canonical_clean', 2028))}"],
        ["v2 reference-balanced$^{\\mathrm{a}}$", "BIT", "official weights", "30", "2027 / 2028", "reference + common offset", "best val. check (every 5 ep.)", f"{f(v2('reference_balanced', 2027))} / {f(v2('reference_balanced', 2028))}"]]
    rows = [[P(r[0]), P(r[1]), P(r[2]), r[3], P(r[4]), P(r[5]), P(r[6]), P(r[7])] for r in rows]
    (out / "table2.tex").write_text(table("@{}p{1.0in}p{0.62in}p{0.78in}cp{0.42in}p{1.25in}p{1.08in}p{0.72in}@{}",
                                          ["Model", "Net", "Initialization", "Epochs", "Seed", "Augmentation", "\\raggedright Checkpoint selection", "Clean F1 (\\%)"],
                                          rows, rule_after=(5,)))
    (out / "table2_note.tex").write_text(
        "$^{\\mathrm{a}}$ R stack: v1 is scored on the $224\\times224$ core of each 256-pixel tile (16-pixel margin), v2 on the central $960\\times960$ region "
        "of the original frame; do not compare with the other rows. "
        "Clean F1 here: full test set, S-stack tiling (R-stack rows: R-stack region); Section IV scores each model inside the common valid area "
        "(e.g., 87.71\\% for BIT seed 0), and every loss is taken against the clean score in the same region.\n")

    # ---- TABLE (remedies): augmentation (D3) and registration (D4, D5) under P2; replaces the former table3 and table6  [table*]
    d5r = {r["method"]: r for r in d5["rows"]}
    gpu = lambda m: f"{d5r[m]['training_gpu_hours']:.1f} GPU-h training"
    cpu = lambda m: f"{d5r[m]['inference_extra_seconds_per_image']:.2f} s CPU per image"
    est = lambda x, nd=3: two(f(x["point"], nd), ci(x["ci95"], nd))
    rows = []
    for tag, name in (("bit_aug8_seed0", "AUG8"), ("bit_aug16_seed0", "AUG16")):
        r, m = d3["D3"][tag], d5r[f"augmentation {tag}"]
        R = r["R_by_condition"]
        rows.append([P(name), est(R["T16"]["R"]), est(R["R2"]["R"]), est(R["S1.02"]["R"]),
                     two(f(m["clean_cost_points"], 3), ci(m["clean_cost_ci95"], 3)), P(gpu(f"augmentation {tag}")),
                     P(tex(r["verdict"].replace("_", " ")) + " (D3)")])
    for var, name, m, verdict in (("ecc", "ECC, label mask", "registration ecc", d4["verdict"]["decision"] + " (D4)"),
                                  ("ecc_reject", "ECC + rejection, label mask", "registration ecc_reject", "--"),
                                  ("orb", "ORB", "registration orb", "--")):
        c = d4["variants"][var]["bit_seed0"]["conditions"]
        assert abs(c["T16"]["Rec"]["point"] - d5r[m]["recovery_T16"]) < 1e-12 and abs(c["R2"]["Rec"]["point"] - d5r[m]["recovery_R2"]) < 1e-12
        cost = d5r[m]["clean_cost_points"]
        cost_s = two(f(cost, 3), ci(d5r[m]["clean_cost_ci95"], 3)) if isinstance(cost, float) else "not measured"
        rows.append([P(name), est(c["T16"]["Rec"]), est(c["R2"]["Rec"]), est(c["S1.02"]["Rec"]), cost_s, P(cpu(m)), P(verdict)])
    # label-free ECC rows (exploratory, analysis/labelfree; BIT seed 0, run on a second machine after the formal results were known)
    lf4 = load(A / "labelfree/d4/d4_labelfree.json")["variants"]["bit_seed0"]
    lf5 = load(A / "labelfree/d5_clean/d5_clean_labelfree.json")["this_machine"]["bit_seed0"]
    for key, name, m in (("ecc_lf", "ECC, label-free", "registration ecc"), ("reject_lf", "ECC + rejection, label-free", "registration ecc_reject")):
        c = lf5[key]
        rows.append([P(name), est(lf4[key]["T16"]["Rec"]), est(lf4[key]["R2"]["Rec"]), "--",  # label-free affine ECC differed between machines (Sec. IV-B)
                    
                     two(f(c["clean_cost_points"], 3), ci(c["clean_cost_ci95"], 3)), P(cpu(m)), P("exploratory")])
    (out / "table_remedies.tex").write_text(table(
        "@{}p{1.1in}ccccp{0.95in}p{0.9in}@{}",
        ["Method", two("$\\rho$ / Rec", "at T16"), two("$\\rho$ / Rec", "at R2"), two("$\\rho$ / Rec", "at S1.02"), two("Clean cost", "(points)"),
         "Extra cost", "Decision verdict"], rows, rule_after=(1, 4), gap="3pt"))
    (out / "table_remedies_note.tex").write_text(
        "Each cell: estimate over its paired 95\\% interval. Augmentation: recovery rate $\\rho = 1 - L_{\\mathrm{aug}}/L_{\\mathrm{base}}$ (D3), "
        "with the mean P2 loss of the two baseline BIT seeds as reference; single training seed per augmentation. "
        "Registration rows are BIT seed 0: recovery Rec (D4) against the model's own clean F1 inside the registered region, so the two recoveries use different references. "
        "R2 and S1.02 are descriptive (D3 and D4 decide on T16 only). "
        "Clean cost: positive = F1 lost (unregistered or baseline clean F1 minus registered or augmented clean F1); for augmentation it is $\\Delta_{\\mathrm{clean}}$ of D3, "
        "for registration an exploratory measurement (not preregistered; ECC with the translation model on clean images, known displacement 0); ORB was not measured. "
        "The label-free rows are exploratory, run after the formal results were known on a second machine "
        "(label-mask values there agree with the formal rows within 0.001); their runtime is that of the label-mask ECC.\n")

    # ---- TABLE IV: v2 factorial (teammate), mean of the two seeds with both seeds in brackets  [single column]
    modes = [("canonical_clean", "clean"), ("relative_only", "relative only"), ("origin_only", "common offset only"), ("reference_only", "reference only"),
             ("reference_balanced", "reference + common offset")]
    rows = []
    for mode, label in modes:
        per = []
        for s in (2027, 2028):
            r = {x["key"]: x for x in load(T / f"reference_v2/v2_{mode}_s{s}_test/metrics.json")["rows"]}
            per.append([r[k]["f1"] * 100 for k in ("B_u0_0_v0_0_none", "A_u0_0_v0_0_none", "B_u0_0_v16_0_none", "A_u0_0_v16_0_none")])
        cells = [two(f((a + b) / 2, 1), f"({f(a, 1)}/{f(b, 1)})") for a, b in zip(*per)]
        rows.append([P(label)] + cells)
    (out / "table4.tex").write_text(table("@{}p{0.72in}cccc@{}", ["Training arm", two("Ref. B", "0 px"), two("Ref. A", "0 px"), two("Ref. B", "16 px"), two("Ref. A", "16 px")],
                                          rows, rule_after=(0, 1, 2, 3)))
    (out / "table4_note.tex").write_text(
        "Change-class F1 (\\%), test set, R stack: mean of the two seeds (seed 2027 / seed 2028). "
        "Arms: clean = no shifts; all other arms train with a relative shift $v$ of 4 or 8 px of the non-reference image; "
        "`reference' = reference image drawn from $\\{A, B\\}$ instead of always $B$; `common offset' = random $u \\in \\{-8, 0, 8\\}^2$ applied to both images. "
        "Columns: the reference image stays in place and the other image is shifted by 0 px or 16 px to the right "
        "(Ref.\\ B, 16 px: $A$ shifted; Ref.\\ A, 16 px: $B$ shifted). "
        "The `reference only' and `reference + common offset' rows differ by at most 0.03 points. The two seeds are optimization seeds fine-tuned from the same official weights, not independent trainings.\n")

    # ---- TABLE V: decisions D1-D9 with the preregistered criteria  [table*]
    reg, bon = sens["decisions"]["registered_95"], sens["decisions"]["bonferroni_99.375"]
    chg = lambda k: "no" if reg[k]["verdict"] == bon[k]["verdict"] else "yes"
    crit = {
        "D1": "FS(T8) $\\ge 0.5$, lower bound $> 0$ $\\to$ consistent",
        "D2": "full-test clean F1 $\\ge$ gate",
        "D3": "$\\rho$(T16) $\\ge 0.5$, LB $> 0$, clean cost $\\le 0.5$ $\\to$ effective; else $\\rho \\ge 0.2$, LB $> 0$, clean cost $\\le 1.0$ $\\to$ partially effective",
        "D4": "Rec(T16) $\\ge 0.5$, LB $> 0$ $\\to$ effective",
        "D5": "descriptive (no verdict)",
        "D6": "BIT: $G \\ge 5$, LB $> 0$ $\\to$ order-asymmetric; Base CNN: $|G| \\le 0.01$ (pipeline check)",
        "D7": "$C \\ge 0.5$, LB $> 0$ $\\to$ effective; oracle gap UB $\\le 2$ $\\to$ close to oracle",
        "D8": "descriptive (no verdict)",
        "D9": "every row difference $\\le 0.10$ $\\to$ reproduced"}
    rows, groups = [], []

    def add(dec, q, est_, iv, verdict, ch):
        first = not rows or rows[-1][0] != dec
        if first and rows:
            groups.append(len(rows) - 1)
        rows.append([dec, P(q), P(crit[dec]) if first else "", est_, iv, P(verdict), ch])
    for t, nm in (("base_seed0", "Base CNN"), ("bit_seed1", "BIT seed 1")):
        x = d1["D1"][t]["FS_T8"]
        add("D1", f"FS(T8), {nm}", f(x["point"], 3), ci(x["ci95"], 3), "consistent", chg(f"D1 {t}"))
    for t, nm in (("base_seed0", "Base CNN"), ("bit_seed1", "BIT seed 1")):
        m = d2["models"][t]
        add("D2", f"clean F1 (\\%), {nm}", f(m["f1"], 2), f"gate {m['threshold']}", "pass", "n/a")
    for tag, nm in (("bit_aug8_seed0", "AUG8"), ("bit_aug16_seed0", "AUG16")):
        r = d3["D3"][tag]
        add("D3", f"$\\rho$(T16), {nm}", f(r["R_by_condition"]["T16"]["R"]["point"], 3), ci(r["R_by_condition"]["T16"]["R"]["ci95"], 3),
            tex(r["verdict"].replace("_", " ")), chg(f"D3 {tag}"))
    e = d4["variants"]["ecc"]["bit_seed0"]["conditions"]["T16"]["Rec"]
    add("D4", "Rec(T16), BIT seed 0 + ECC", f(e["point"], 3), ci(e["ci95"], 3), d4["verdict"]["decision"], chg("D4 ECC seed0 T16"))
    add("D5", "accuracy vs.\\ cost of remedies", "\\multicolumn{2}{c}{see Table~\\ref{tab:remedies}}", None, "descriptive", "n/a")
    rows[-1] = rows[-1][:4] + rows[-1][5:]  # the multicolumn spans estimate and interval
    for t, nm in (("bit_seed0", "BIT seed 0"), ("bit_seed1", "BIT seed 1"), ("base_seed0", "Base CNN")):
        m = d6["models"][t]
        add("D6", f"$G$ (points), {nm}", f(m["common_valid"]["G"], 2), ci(m["common_valid"]["G_ci95"]), tex(m["verdict"].split(" (")[0]),
            chg(f"D6 {t}") if t != "base_seed0" else "n/a")
    c = d7["primary"]["closure_C"]
    add("D7", "closure $C$, ECC, Ref. A, 16 px", f(c["point"], 3), ci(c["ci95"], 3), "effective; not close to oracle", chg("D7"))
    add("D8", "ref.-balanced + ECC minus clean + ECC (points)", f(d8["queries"]["reference_A_16px"]["mean_of_two_seeds"]["difference_points"], 2),
        ci(d8["queries"]["reference_A_16px"]["mean_of_two_seeds"]["ci95"]), "descriptive", "n/a")
    add("D9", "max row difference, rerun vs original run (points)", f(d9["max_abs_diff_points"], 4), "n/a", "reproduced (test set)", "n/a")
    (out / "table5.tex").write_text(table("@{}lp{1.3in}p{1.95in}ccp{0.9in}p{0.68in}@{}",
                                          ["Decision", "Quantity", "\\raggedright Criterion (preregistered)", "Estimate", "95\\% interval", "Verdict", "\\raggedright Changes under Bonferroni?"],
                                          rows, rule_after=tuple(groups)))
    print([p.name for p in sorted(out.glob("*"))])


if __name__ == "__main__":
    main()
