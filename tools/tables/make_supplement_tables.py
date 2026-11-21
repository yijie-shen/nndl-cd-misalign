#!/usr/bin/env python3
"""Tables of report/supplement/SUPPLEMENT.pdf from committed result JSON (tabular bodies only)."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"
CONDS = ["clean", "T1", "T2", "T4", "T8", "T16", "R0.5", "R1", "R2", "S1.01", "S1.02", "L2", "L4", "L8"]
NONCLEAN = CONDS[1:]


def load(p):
    return json.loads(Path(p).read_text())


def tab(cols, header, rows, size="\\scriptsize"):
    return "\n".join([size, f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"] +
                     [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def cell(f1, ci):
    return f"{f1:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    out = ap.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    d1, d3, d4, l3 = load(A / "formal/d1/analysis_d.json"), load(A / "formal/d3/analysis_d.json"), load(A / "formal/d4_exact/d4_exact.json"), load(A / "l3/test/summary.json")
    models = [("bit_seed0", "BIT seed 0", d1), ("bit_seed1", "BIT seed 1", d1), ("base_seed0", "Base CNN seed 0", d1),
              ("bit_aug8_seed0", "BIT + AUG8", d3), ("bit_aug16_seed0", "BIT + AUG16", d3)]
    # S1-S5: F1 by condition and convention
    for i, (tag, name, src) in enumerate(models, 1):
        prot = src["models"][tag]["protocols"]
        rows = [[c] + [cell(prot[p][c]["f1"], prot[p][c]["f1_ci95"]) for p in ("P1", "P2", "P3")] for c in CONDS]
        (out / f"s_model{i}.tex").write_text(tab("llll", ["Condition", "P1", "P2", "P3"], rows))
        (out / f"s_model{i}_name.tex").write_text(name)
    # S6: recovery rate for all 78 cells
    cols = [("ecc", "bit_seed0", "ECC, seed 0"), ("ecc", "bit_seed1", "ECC, seed 1"), ("ecc_reject", "bit_seed0", "ECC+rej., seed 0"),
            ("ecc_reject", "bit_seed1", "ECC+rej., seed 1"), ("orb", "bit_seed0", "ORB, seed 0"), ("orb", "bit_seed1", "ORB, seed 1")]
    rows = []
    for c in NONCLEAN:
        row = [c]
        for v, s, _ in cols:
            r = d4["variants"][v][s]["conditions"][c]["Rec"]
            row.append(f"{r['point']:.3f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]" if r["ci95"] else f"{r['point']:.3f}")
        rows.append(row)
    (out / "s_registration_rec.tex").write_text(tab("lcccccc", ["Condition"] + [n for _, _, n in cols], rows))
    # S7: F1 clean / unregistered / registered (seed 0, ECC)
    rows = []
    for c in NONCLEAN:
        e = d4["variants"]["ecc"]["bit_seed0"]["conditions"][c]
        o = d4["variants"]["orb"]["bit_seed0"]["conditions"][c]
        rows.append([c, f"{e['clean_f1']:.2f}", f"{e['raw_f1']:.2f}", f"{e['registered_f1']:.2f}", f"{o['clean_f1']:.2f}", f"{o['raw_f1']:.2f}", f"{o['registered_f1']:.2f}"])
    (out / "s_registration_f1.tex").write_text(tab("lcccccc", ["Condition", "clean", "unreg.", "ECC", "clean", "unreg.", "ORB"], rows))
    # S8: failure rates and CPU time
    lg = d4["registration_logs"]
    rows = []
    for c in NONCLEAN:
        row = [c]
        for v, m in (("ecc", "ecc"), ("ecc_reject", "ecc"), ("orb", "orb")):
            x = lg[v][m][c]
            nat = x["failure_rate_native_adjusted"]
            row.append(f"{100 * x['failure_rate_v2']:.0f} / {('n/a' if nat is None else f'{100 * nat:.0f}')} / {x['median_cpu_seconds']:.2f}")
        rows.append(row)
    (out / "s_registration_failure.tex").write_text(tab("lccc", ["Condition", "ECC", "ECC + rejection", "ORB"], rows))
    # S9: L3 estimator audit
    rows = []
    for m, name in (("phase", "Phase correlation"), ("ecc", "Multi-scale ECC"), ("orb", "ORB + RANSAC")):
        for lvl in ("clean", "T1", "T2", "T4", "T8", "T16"):
            s = l3["summary"][m][lvl]
            rows.append([name if lvl == "clean" else "", lvl, f"{100 * s['accept_rate']:.0f}", f"{s['err_known_median']:.2f}", f"{s['err_known_p90']:.2f}",
                         f"{s['err_vs_known_plus_native_median']:.2f}", f"{s['err_vs_known_plus_native_p90']:.2f}", f"{s['cpu_seconds_median']:.2f}"])
    (out / "s_l3.tex").write_text(tab("llrrrrrr", ["Estimator", "Level", "Accepted (\\%)", "Err. known med.", "Err. known p90", "Err. +native med.", "Err. +native p90", "CPU s / image"], rows))
    print([p.name for p in sorted(out.glob("*.tex"))])


if __name__ == "__main__":
    main()
