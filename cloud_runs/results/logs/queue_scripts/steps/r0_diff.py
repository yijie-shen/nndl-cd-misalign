#!/usr/bin/env python3
"""D9 差值表：新结果 vs 组员原结果，逐行（按 rows[].key）比较 f1（百分点），一致性结果比较 mean_abs_probability_difference / hard_disagreement_fraction（×100）。
用法：r0_diff.py NEW_RESULTS_DIR ORIG_RESULTS_DIR OUT_PREFIX    只描述，永远退出码 0。"""
import csv, json, sys
from pathlib import Path
new_root, old_root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.parent.mkdir(parents=True, exist_ok=True)
FIELDS = ("f1", "mean_abs_probability_difference", "hard_disagreement_fraction")
rows, missing = [], []
for old_file in sorted(old_root.rglob("metrics.json")):
    rel = old_file.parent.relative_to(old_root)
    new_file = new_root / rel / "metrics.json"
    if not new_file.is_file():
        missing.append(str(rel)); continue
    o, n = json.loads(old_file.read_text()), json.loads(new_file.read_text())
    if o.get("status") != "complete" or "rows" not in o: continue
    nmap = {r.get("key"): r for r in n.get("rows", [])}
    for r in o["rows"]:
        k = r.get("key"); m = nmap.get(k)
        for fld in FIELDS:
            if fld in r:
                if m is None or fld not in m:
                    rows.append((str(rel), k, fld, r[fld] * 100, "", "MISSING")); continue
                d = (m[fld] - r[fld]) * 100
                rows.append((str(rel), k, fld, r[fld] * 100, m[fld] * 100, d))
with open(str(out) + ".csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["result_dir", "key", "field", "orig_pp", "new_pp", "diff_pp"]); w.writerows(rows)
num = [abs(r[5]) for r in rows if isinstance(r[5], float)]
over = [r for r in rows if isinstance(r[5], float) and abs(r[5]) > 0.10]
s = {"result_dirs_compared": len({r[0] for r in rows}), "rows_compared": len(num), "rows_missing_in_new": sum(1 for r in rows if r[5] == "MISSING"),
     "dirs_missing_in_new": missing, "max_abs_diff_pp": max(num) if num else None, "rows_over_0.10pp": len(over),
     "D9_verdict_rule": "all |diff| <= 0.10 pp -> independently reproduced",
     "D9_all_within_0.10": (not over) and not missing and all(r[5] != "MISSING" for r in rows)}
Path(str(out) + "_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
print("D9_DIFF", json.dumps(s, ensure_ascii=False))
for r in sorted(over, key=lambda r: -abs(r[5]))[:20]: print("OVER", r)
