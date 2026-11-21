#!/usr/bin/env python3
"""EXPLORATORY (not preregistered): ECC registration cost on CLEAN images (A unperturbed -> B), using the F4 code unchanged
(tools/register_a_to_b.py, repo commit 2f954c3 == c763b29 for this file, SHA256 33d7c3ff...).
Only the minimum needed to run the F4 code on the 'clean' condition is added here, nothing in the repo is modified:
  * the F4 module's condition list is extended with 'clean' (argparse choices),
  * ECC motion model for 'clean': translation (same as T and L families; the clean condition has no family -> DECISION FLAG),
  * known displacement = exactly zero: identity-translation metas are written to a scratch params dir (the repo's clean metas have no matrix).
Everything else (ECC scales/criteria/mask, rejection rule, v7 columns, valid-area logic, log format) is the F4 code."""
import json, sys
from pathlib import Path
import cv2
sys.path.insert(0, "/root/work/code/tools")
import register_a_to_b as reg

params_src = Path(sys.argv[sys.argv.index("--params") + 1])
scratch = Path(sys.argv[sys.argv.index("--params") + 1] + "_clean_exploratory")
(scratch / "clean").mkdir(parents=True, exist_ok=True)
for f in sorted((params_src / "clean").glob("*.json")):
    meta = json.loads(f.read_text())
    meta.update({"kind": "translation", "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "pixels": 0.0, "dx": 0.0, "dy": 0.0})
    (scratch / "clean" / f.name).write_text(json.dumps(meta))
argv = [a for a in sys.argv[1:]]
argv[argv.index("--params") + 1] = str(scratch)
reg.CONDITIONS = ["clean_placeholder"] + ["clean"] + [c for c in reg.CONDITIONS[1:]]
reg.FAMILY_MODEL["c"] = cv2.MOTION_TRANSLATION
sys.argv = [sys.argv[0]] + argv
reg.main()
