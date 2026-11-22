#!/usr/bin/env python3
"""EXPLORATORY (run after the formal results were known): R-stack D7 and D8 with a label-free chrono_ecc, on one machine.

Only the ECC exclusion mask changes (label-assisted `la` = registered setting, label-free `lf` = all pixels count).
The evaluator is the frozen ref_stack code (reference_study.evaluate_panel; 256 core + 32 halo, scored on [32, 992)^2,
bf16 autocast as in the cloud runs), driven through the device switch NNDL_DEVICE.

Stages:
  estimates  per original, condition and variant: chrono_ecc and chrono_ecc_rel corrections (process pool; the estimates do not
             depend on the model, so they are computed once and reused for every model)
  evaluate   per model: counts per original for chrono_none / chrono_oracle (shared) and chrono_ecc / chrono_ecc_rel (la, lf)
The statistics (closure C, gap decomposition, native-offset cost, D8) are computed by tools/labelfree_analyze.py.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ref_stack" / "scripts"), str(ROOT / "third_party" / "BIT_CD"), str(ROOT / "tools")]

SHIFTS = [(0, 0), (8, 0), (6, 6), (16, 0), (24, 0)]
TEAMMATE = ROOT.parent / "teammate_handoff_2026-11-20" / "Group23_Handoff" / "code"
MODELS = {  # name -> (checkpoint, registered SHA256 as recorded by the cloud runs)
    "official": (ROOT / "third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt",
                 "c159ba76143447f58c9f367ce8126a0014f2e4ba218cdb97cca173952c38cb3b"),
    "v2_canonical_clean_s2027": (TEAMMATE / "runs/v2_canonical_clean_s2027/best.pt",
                                 "dea34bd7d8c2768d206b7b00551580547f5a794013a5dc1c2a98023301fb2d70"),
    "v2_canonical_clean_s2028": (TEAMMATE / "runs/v2_canonical_clean_s2028/best.pt",
                                 "efe74993b40e8a5e369a7bcd9c3624fc2e2dfa0b86cc96805c350beb85cc42fc"),
    "v2_reference_balanced_s2027": (TEAMMATE / "runs/v2_reference_balanced_s2027/best.pt",
                                    "e587eb96a48d700f85c508c65981ff3b0caaeb9d92a8d86d60c732820e2b429e"),
    "v2_reference_balanced_s2028": (TEAMMATE / "runs/v2_reference_balanced_s2028/best.pt",
                                    "46840f7a5138d355e7abfb54c7408ed5a4f3be983ad079b1c7f99aa4d231f270")}


def all_conditions(rs):
    out = []
    for vx, vy in SHIFTS:
        out.extend([rs.condition("B", v=(vx, vy)), rs.condition("A", u=(vx, vy), v=(-vx, -vy))])
    return out


def conditions_for(rs, model):
    """Which queries each model needs: everything for the clean anchors; D8 queries for the reference-balanced models; A16 for official."""
    keep = {"official": {"A_u16_0_v-16_0"},
            "v2_reference_balanced_s2027": {"A_u16_0_v-16_0", "B_u0_0_v16_0", "A_u0_0_v0_0"}}
    keep["v2_reference_balanced_s2028"] = keep["v2_reference_balanced_s2027"]
    wanted = keep.get(model)
    return [c for c in all_conditions(rs) if wanted is None or c["key"] in wanted]


METHODS = {"official": {"la": ["chrono_none", "chrono_oracle", "chrono_ecc"], "lf": ["chrono_ecc"]},
           "reference_balanced": {"la": ["chrono_ecc"], "lf": ["chrono_ecc"]},
           "canonical_clean": {"la": ["chrono_none", "chrono_oracle", "chrono_ecc", "chrono_ecc_rel"],
                               "lf": ["chrono_ecc", "chrono_ecc_rel"]}}


def methods_for(model):
    group = "official" if model == "official" else ("reference_balanced" if "reference_balanced" in model else "canonical_clean")
    return METHODS[group]


def load_frame(data, name):
    frame = np.empty((1024, 1024, 7), np.uint8)
    for channel, sl in (("A", slice(0, 3)), ("B", slice(3, 6))):
        with Image.open(data / channel / name) as image:
            frame[:, :, sl] = np.asarray(image.convert("RGB"))
    with Image.open(data / "label" / name) as image:
        frame[:, :, 6] = np.asarray(image.convert("L")) // 255
    return frame


def estimate_worker(job):
    """One original: corrections of both ECC variants for the queries listed, both chrono_ecc and chrono_ecc_rel."""
    import cv2
    cv2.setNumThreads(1)
    import reference_ecc as recc
    import reference_study as rs
    index, name, data, keys = job
    frame = load_frame(data, name)
    out = {}
    for variant in ("la", "lf"):
        recc.USE_LABEL_MASK = variant == "la"
        zero_cache = {}
        for c in all_conditions(rs):
            if c["key"] not in keys:
                continue
            for relative in (False, True):
                started = time.process_time()
                out[(variant, relative, c["key"], index)] = (
                    recc.ecc_estimate_frame(frame, c, relative, zero_cache, (index, c["reference"], tuple(c["u"]))),
                    time.process_time() - started)
    return out


def stage_estimates(args):
    import reference_study as rs
    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    elif len(names) != 128:
        raise ValueError("expected 128 test originals")
    keys = {c["key"] for c in all_conditions(rs)}
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "ecc_estimates.pkl"
    results = {}
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, out in enumerate(pool.map(estimate_worker, [(i, n, args.data, keys) for i, n in enumerate(names)], chunksize=1), 1):
            results.update(out)
            if count % 8 == 0 or count == len(names):
                target.write_bytes(pickle.dumps({"names": names, "estimates": results}))
                print(f"  {count}/{len(names)} originals, {time.time() - started:.0f} s", flush=True)


def stage_evaluate(args):
    import torch
    os.environ["NNDL_DEVICE"] = args.device
    os.environ["NNDL_LOADER_WORKERS"] = "0"
    import reference_study as rs
    import study
    study.DEVICE = args.device
    study.COUNT_DEVICE = "cpu" if args.device == "mps" else args.device
    study.LOADER_WORKERS = 0
    checkpoint, expected = MODELS[args.model]
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{args.model}: checkpoint SHA256 {digest} differs from the recorded one")
    saved = pickle.loads((args.output / "ecc_estimates.pkl").read_bytes())
    estimates, names = saved["estimates"], saved["names"]
    if args.limit:
        names = names[:args.limit]
    study.seed_all(2027)
    frames = rs.Frames(args.data, args.limit)
    assert frames.names == names
    model = study.load_model(str(checkpoint))
    conditions = conditions_for(rs, args.model)
    plan = methods_for(args.model)
    for variant in ("la", "lf"):
        methods = plan[variant]
        out = args.output / "counts" / variant / args.model
        if (out / "metrics.json").exists():
            print("already complete:", out, flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)

        def lookup(frame, c, relative=False, zero_cache=None, key=None, variant=variant):
            return estimates[(variant, relative, c["key"], key[0])][0]
        rs.ecc_estimate_frame = lookup
        result = rs.evaluate_panel(model, frames, conditions, 16, tuple(methods), 0, out, False)
        result.update({"device": args.device, "precision": ("fp32 (torch 2.5.1 disables bf16 autocast on MPS)" if args.device == "mps" else "bf16 autocast"), "variant": variant, "model": args.model,
                       "checkpoint_sha256": digest, "torch": torch.__version__, "methods": methods})
        study.write_json(out / "metrics.json", result)
        print("done", variant, args.model, f"{result['seconds']:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("estimates")
    p.add_argument("--workers", type=int, default=10)
    p.set_defaults(func=stage_estimates)
    p = sub.add_parser("evaluate")
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--device", default="mps")
    p.set_defaults(func=stage_evaluate)
    for p in sub.choices.values():
        p.add_argument("--data", type=Path, required=True, help="levir_1024/test (A, B, label)")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--limit", type=int, help="smoke test: first N originals")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
