#!/usr/bin/env python3
"""EXPLORATORY (run after the formal results were known): S-stack D4 and D5 clean cost with a label-free ECC, on one machine.

The only change against the registered F4 procedure is the ECC exclusion mask: label-assisted (`la`, registered setting)
versus label-free (`lf`, all valid pixels count, no label anywhere in the registration). Everything else is the frozen code:
tools/register_a_to_b.py (scales, motion model by family, 100 it, eps 1e-6, 32 px rejection rule), the frozen perturbations
(make_perturb.transform), BIT inference on non-overlapping 256 px tiles of the 1024 px originals (tools/eval_perturb.py),
scoring inside (registered valid AND common valid), 128 originals, 2000 bootstrap draws, seed 2026, percentile intervals.

Stages (all resumable, outputs only under --output):
  register  per original and condition: ECC warps for la and lf (CPU, process pool), with the F4 log fields
  infer     per model: clean / raw (unregistered) / registered predictions on this machine -> per-original confusions inside each
            variant's region; also agreement with the stored cloud predictions (hardware check)
  analyze   Rec with intervals, D5 clean cost, registration logs, comparison with the committed cloud numbers
"""
import argparse
import gzip
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import analyze_d as ad
import register_a_to_b as reg
from make_perturb import CONDITIONS, image_parameters, transform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "BIT_CD"))
PERTURBED = CONDITIONS[1:]
KINDS = ("la", "lf")
MODELS = {"bit_seed0": ("results/v5_download/best_ckpt.pt", "base_transformer_pos_s4_dd8",
                        "d946ece69afd6a35b9d3c5c613bfd4ccfd21664db1649e51c73a60b5d42afaee"),
          "bit_seed1": ("../cloud_ops/results/f2_bit_seed1/checkpoints/f2_bit_seed1/best_ckpt.pt", "base_transformer_pos_s4_dd8",
                        "6555a7540c749b3919c20a9ff46b711e268fbbae3a511518fa3889cbe798a8c3")}


def load(path, mode):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode)).copy()


def native_offsets(v7_path):
    records = json.loads(Path(v7_path).read_text())
    return {r["name"]: r["shift"]["ecc"] for r in records
            if r.get("split") == "test" and r.get("shift") and r["shift"].get("ecc") is not None}


def perturbed_input(a, condition, name):
    """A', its validity and the perturbation metadata; 'clean' = A unchanged, known displacement zero (D5 clean cost)."""
    if condition == "clean":
        meta = {"kind": "translation", "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "pixels": 0.0}
        return a, np.full(a.shape[:2], 255, np.uint8), meta
    return transform(a, condition, image_parameters(name))


def ecc_for(condition):
    return cv2.MOTION_TRANSLATION if condition == "clean" else reg.ecc_motion(condition)


def region_of(a_pert, a_valid, warp, common):
    return reg.apply_registration(a_pert, a_valid, warp, common)[1] > 0


# ------------------------------------------------------------------------------------------------------------ register
def register_worker(job):
    name, data, valid_dir, native, conditions = job
    cv2.setNumThreads(1)
    a, b = load(data / "A" / name, "RGB"), load(data / "B" / name, "RGB")
    label = load(data / "label" / name, "L")
    common = load(valid_dir / name, "L")
    out = {}
    for condition in conditions:
        a_pert, a_valid, meta = perturbed_input(a, condition, name)
        for kind in KINDS:
            started = time.process_time()
            try:
                warp, score = reg.register_ecc(a_pert, a_valid, b, reg.unchanged_mask(label, label_free=(kind == "lf")),
                                               ecc_for(condition))
                message = ""
            except (cv2.error, ValueError) as exc:
                warp, score, message = None, None, str(exc)
            seconds = time.process_time() - started
            rejected = bool(reg.rejects(warp, b.shape[:2]))
            row = {"warp": None if warp is None else warp.tolist(), "seconds_cpu": seconds, "converged": warp is not None,
                   "rejected": rejected, "score": score, "message": message, "known_shift_px": meta.get("pixels", 0.0),
                   "region_ecc": int(region_of(a_pert, a_valid, warp, common).sum()),
                   "region_reject": int(region_of(a_pert, a_valid, None if rejected else warp, common).sum())}
            if condition != "clean":
                for variant, w in (("ecc", warp), ("reject", None if rejected else warp)):
                    measured = w is not None or (variant == "reject" and rejected)
                    row[f"error_{variant}"] = reg.geometric_error(meta, w, b.shape[:2]) if measured else None
                    row[f"error_native_{variant}"] = (reg.geometric_error(meta, w, b.shape[:2], target_offset=native[name])
                                                      if measured and name in native else None)
            out[(kind, condition, name)] = row
    return out


def stage_register(args):
    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    elif len(names) != 128:
        raise ValueError("expected 128 test originals")
    conditions = ["clean"] + PERTURBED if args.conditions is None else args.conditions
    native = native_offsets(args.v7)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "registrations.pkl"
    results = pickle.loads(target.read_bytes()) if target.exists() else {}
    todo = [n for n in names if any((k, c, n) not in results for k in KINDS for c in conditions)]
    print(f"registering {len(todo)} originals x {len(conditions)} conditions x 2 variants", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, out in enumerate(pool.map(register_worker, [(n, args.data, args.valid, native, conditions) for n in todo],
                                             chunksize=1), 1):
            results.update(out)
            if count % 8 == 0 or count == len(todo):
                target.write_bytes(pickle.dumps(results))
                print(f"  {count}/{len(todo)} originals, {time.time() - started:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------------------------- infer
def load_net(model, device):
    import hashlib
    import torch
    from models.networks import define_G
    path, net_name, expected = MODELS[model]
    path = ROOT / path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{model}: checkpoint SHA256 {digest} differs from the registered one")
    net = define_G(argparse.Namespace(net_G=net_name, pretrained_backbone=False), gpu_ids=[])
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["model_G_state_dict"])
    return net.to(device).eval(), digest


class Predictor:
    """BIT on the 16 non-overlapping 256 px tiles of a 1024 px pair (same normalisation as tools/eval_perturb.py)."""

    def __init__(self, net, device):
        import torch
        self.torch, self.net, self.device = torch, net, device

    def __call__(self, a, b):
        torch = self.torch

        def tiles(image):
            t = np.stack([image[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] for r in range(4) for c in range(4)])
            return torch.from_numpy(t).permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.5).to(self.device)
        with torch.inference_mode():
            pred = self.net(tiles(a), tiles(b)).argmax(1).cpu().numpy().astype(bool)
        return pred.reshape(4, 4, 256, 256).transpose(0, 2, 1, 3).reshape(1024, 1024)


def cm_in(pred, truth, valid):
    return np.array([[(valid & ~truth & ~pred).sum(), (valid & ~truth & pred).sum()],
                     [(valid & truth & ~pred).sum(), (valid & truth & pred).sum()]], np.int64)


def cloud_prediction(root, tag, condition, name):
    from analyze import assemble
    return assemble(Path(root) / f"v3p_{tag}_P2_{condition}" / "pred", name)


def stage_infer(args):
    import torch
    device = torch.device(args.device)
    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    registrations = pickle.loads((args.output / "registrations.pkl").read_bytes())
    conditions = ["clean"] + PERTURBED if args.conditions is None else args.conditions
    net, digest = load_net(args.model, device)
    predict = Predictor(net, device)
    cloud_root = {"bit_seed0": (args.seed0_results, "own"), "bit_seed1": (args.seed1_pred, "bit_seed1")}[args.model]
    target = args.output / f"infer_{args.model}.pkl"
    done = pickle.loads(target.read_bytes()) if target.exists() else {}
    started = time.time()
    count = 0
    for name in names:
        if all((c, name) in done for c in conditions):
            continue
        a, b = load(args.data / "A" / name, "RGB"), load(args.data / "B" / name, "RGB")
        truth = load(args.data / "label" / name, "L") == 255
        common = load(args.valid / name, "L")
        clean_pred = predict(a, b)
        for condition in conditions:
            if (condition, name) in done:
                continue
            a_pert, a_valid, meta = perturbed_input(a, condition, name)
            raw_pred = clean_pred if condition == "clean" else predict(a_pert, b)
            entry = {}
            variants = {}
            for kind in KINDS:
                row = registrations[(kind, condition, name)]
                warp = None if row["warp"] is None else np.array(row["warp"])
                rejected = row["rejected"]
                aligned, valid = reg.apply_registration(a_pert, a_valid, warp, common)
                pred = predict(aligned, b) if warp is not None else raw_pred
                variants[f"ecc_{kind}"] = (valid > 0, pred)
                _, valid_rej = reg.apply_registration(a_pert, a_valid, None if (rejected or warp is None) else warp, common)
                variants[f"reject_{kind}"] = (valid_rej > 0, raw_pred if (rejected or warp is None) else pred)
            variants["none"] = (reg.apply_registration(a_pert, a_valid, None, common)[1] > 0, raw_pred)
            for variant, (region, pred) in variants.items():
                entry[variant] = {"region_pixels": int(region.sum()), "clean_cm": cm_in(clean_pred, truth, region),
                                  "raw_cm": cm_in(raw_pred, truth, region), "registered_cm": cm_in(pred, truth, region)}
            # hardware check: the stored cloud predictions of the same model (clean = P1 clean, raw = P2 condition)
            if cloud_root[0] is not None and condition in args.check_conditions:
                try:
                    reference = cloud_prediction(cloud_root[0], cloud_root[1], condition, name)
                    region = entry["none"]["region_pixels"]
                    valid_none = variants["none"][0]
                    entry["hardware_check_raw"] = {"pixels": int(valid_none.sum()), "differing_pixels": int(((reference != raw_pred) & valid_none).sum()),
                                                   "cloud_cm": cm_in(reference, truth, valid_none)}
                except (OSError, FileNotFoundError):
                    entry["hardware_check_raw"] = None
            done[(condition, name)] = entry
        count += 1
        if count % 4 == 0:
            target.write_bytes(pickle.dumps(done))
            print(f"  {args.model}: {count} originals, {time.time() - started:.0f} s", flush=True)
    target.write_bytes(pickle.dumps(done))
    (args.output / f"infer_{args.model}.meta.json").write_text(json.dumps(
        {"device": args.device, "checkpoint_sha256": digest, "torch": torch.__version__, "precision": "fp32",
         "seconds_this_run": time.time() - started}, indent=2) + "\n")


# ------------------------------------------------------------------------------------------------------------- analyze
def log_rows(registrations, native, kind, names, conditions):
    """F4-log-like rows (same fields and definitions as tools/register_a_to_b.py) for the unprotected ECC and the 32 px rejection version."""
    rows = {"ecc": [], "ecc_reject": []}
    for condition in conditions:
        for name in names:
            r = registrations[(kind, condition, name)]
            for method, tag in (("ecc", "ecc"), ("ecc_reject", "reject")):
                rejected = r["rejected"] and method == "ecc_reject"
                error, error_native = r[f"error_{tag}"], r[f"error_native_{tag}"]
                converged = r["converged"]
                failure = int(not converged or (error is not None and error > 2))
                failure_native = (int(not converged or error_native > 2)
                                  if name in native and (error_native is not None or not converged) else None)
                rows[method].append({"condition": condition, "method": "ecc", "name": name, "seconds_cpu": r["seconds_cpu"],
                                     "converged": int(converged), "failure": failure, "failure_native": failure_native,
                                     "rejected": int(rejected), "mean_error_px": error})
    return rows


def stack(done, names, condition, variant, key):
    return np.stack([done[(condition, n)][variant][key] for n in names])


def stage_analyze(args):
    import formal_driver as fd
    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    draw = ad.bootstrap_draws()
    registrations = pickle.loads((args.output / "registrations.pkl").read_bytes())
    native = native_offsets(args.v7)
    cloud = json.loads((args.cloud_d4 / "d4_exact.json").read_text())
    cloud_clean = json.loads((args.cloud_d4.parent / "d5_clean" / "d5_clean.json").read_text())
    infers = {m: pickle.loads((args.output / f"infer_{m}.pkl").read_bytes()) for m in args.models}
    perturbed = [c for c in PERTURBED if all((c, n) in next(iter(infers.values())) for n in names)]
    out = {"decision": "D4 + D5 clean cost with a label-free ECC (EXPLORATORY, run after the formal results were known)",
           "what_changed": "only the ECC exclusion mask: label-assisted (la) vs label-free (lf, every valid pixel counts); same frozen code otherwise",
           "machine": json.loads((args.output / f"infer_{args.models[0]}.meta.json").read_text()),
           "bootstrap": {"seed": 2026, "draws": 2000, "clusters": 128},
           "definition": "Rec = (F1_reg - F1_raw) / (F1_clean - F1_raw), all three inside (registered valid AND common valid) of the same variant",
           "variants": {}, "registration": {}, "d5_clean": {}, "hardware_check": {}, "cells_not_computed": []}
    variants = ("ecc_la", "ecc_lf", "reject_la", "reject_lf")
    for model in args.models:
        done = infers[model]
        out["variants"][model] = {}
        for variant in variants:
            cells = {}
            for condition in perturbed:
                cells[condition] = {"region_pixels_total": int(sum(done[(condition, n)][variant]["region_pixels"] for n in names)),
                                    **ad.d4(stack(done, names, condition, variant, "clean_cm"), stack(done, names, condition, variant, "raw_cm"),
                                            stack(done, names, condition, variant, "registered_cm"), draw)}
            out["variants"][model][variant] = cells
        # D5 clean cost
        out["d5_clean"][model] = {}
        for variant in variants:
            clean, reg_cm = stack(done, names, "clean", variant, "clean_cm"), stack(done, names, "clean", variant, "registered_cm")
            boot = ad.f1_boot(clean, draw) - ad.f1_boot(reg_cm, draw)
            out["d5_clean"][model][variant] = {"f1_clean_unregistered": ad.f1_point(clean), "f1_clean_registered": ad.f1_point(reg_cm),
                                               "clean_cost_points": ad.f1_point(clean) - ad.f1_point(reg_cm), "clean_cost_ci95": ad.interval(boot)}
    # registration statistics (model independent)
    for kind in KINDS:
        rows = log_rows(registrations, native, kind, names, perturbed)
        out["registration"][kind] = {m: ad.registration_log_summary(r) for m, r in rows.items()}
        counts = {}
        for condition in perturbed:
            sel = [registrations[(kind, condition, n)] for n in names]
            counts[condition] = {"not_converged": sum(not r["converged"] for r in sel),
                                 "estimate_above_32px_rejected": sum(r["converged"] and r["rejected"] for r in sel),
                                 "no_registration_total": sum(r["rejected"] for r in sel),
                                 "accepted": sum(r["converged"] and not r["rejected"] for r in sel),
                                 "median_cpu_seconds": float(np.median([r["seconds_cpu"] for r in sel]))}
        out["registration"][kind]["counts"] = counts
        clean_sel = [registrations[(kind, "clean", n)] for n in names]
        out["registration"][kind]["clean_counts"] = {"not_converged": sum(not r["converged"] for r in clean_sel),
                                                     "estimate_above_32px_rejected": sum(r["converged"] and r["rejected"] for r in clean_sel)}
    # how different are the two estimators themselves (mean corner/centre displacement between the two warps)
    pts = np.array([[(1023) * x, (1023) * y] for x, y in reg.CORNERS_CENTER], dtype=np.float64)
    difference = {}
    for condition in perturbed:
        gaps, status_differs = [], 0
        for n in names:
            a_, b_ = registrations[("la", condition, n)], registrations[("lf", condition, n)]
            status_differs += int(a_["converged"] != b_["converged"])
            if a_["converged"] and b_["converged"]:
                gaps.append(float(np.linalg.norm(reg.affine_points(np.array(a_["warp"]), pts) - reg.affine_points(np.array(b_["warp"]), pts), axis=1).mean()))
        difference[condition] = {"both_converged": len(gaps), "convergence_status_differs": status_differs,
                                 "median_warp_difference_px": float(np.median(gaps)) if gaps else None,
                                 "p90_warp_difference_px": float(np.quantile(gaps, .9)) if gaps else None,
                                 "images_differing_over_1px": int(sum(g > 1 for g in gaps))}
    out["registration"]["la_vs_lf_warp_difference"] = difference
    # comparison with the committed cloud numbers (hardware check) + label-free vs label-assisted differences
    cloud_variant = {"ecc_la": "ecc", "reject_la": "ecc_reject"}
    for model in args.models:
        compare = {}
        for variant, cloud_name in cloud_variant.items():
            compare[variant] = {}
            for condition in perturbed:
                mac = out["variants"][model][variant][condition]
                ref = cloud["variants"][cloud_name][model]["conditions"][condition]
                compare[variant][condition] = {
                    "rec_mac": mac["Rec"]["point"], "rec_cloud": ref["Rec"]["point"],
                    "rec_difference": (mac["Rec"]["point"] - ref["Rec"]["point"]) if mac["Rec"]["point"] is not None and ref["Rec"]["point"] is not None else None,
                    "clean_f1_mac": mac["clean_f1"], "clean_f1_cloud": ref["clean_f1"],
                    "raw_f1_mac": mac["raw_f1"], "raw_f1_cloud": ref["raw_f1"],
                    "registered_f1_mac": mac["registered_f1"], "registered_f1_cloud": ref["registered_f1"],
                    "region_pixels_mac": mac["region_pixels_total"], "region_pixels_cloud": ref.get("region_pixels_total")}
        out["hardware_check"][model] = {"rec_f1_vs_cloud": compare}
        diffs, total, per = 0, 0, {}
        for (condition, name), entry in infers[model].items():
            check = entry.get("hardware_check_raw")
            if check:
                diffs += check["differing_pixels"]
                total += check["pixels"]
                slot = per.setdefault(condition, [0, 0])
                slot[0] += check["differing_pixels"]
                slot[1] += check["pixels"]
        out["hardware_check"][model]["raw_prediction_agreement_with_cloud"] = {
            "differing_pixels": diffs, "pixels": total, "fraction_differing": (diffs / total) if total else None,
            "per_condition_fraction_differing": {c: v[0] / v[1] for c, v in per.items() if v[1]}}
    # registration reproduction against the cloud's F4 logs and valid masks (label-assisted)
    f4 = args.cloud_f4
    repro = {}
    for condition in perturbed:
        rows = [r for r in fd.read_log(f4 / "reg_logs" / f"main_{condition}.csv") if r["method"] == "ecc"]
        cloud_by_name = {r["name"]: r for r in rows}
        same_conv, close, big = 0, 0, 0
        for n in names:
            r, c = registrations[("la", condition, n)], cloud_by_name[n]
            same_conv += int(r["converged"] == bool(int(c["converged"])))
            if r["converged"] and bool(int(c["converged"])) and c["mean_error_px"]:
                delta = abs(r["error_ecc"] - float(c["mean_error_px"]))
                close += int(delta <= 0.05)
                big += int(delta > 1.0)
        repro[condition] = {"same_convergence_status": same_conv, "mean_error_within_0.05px": close, "mean_error_differs_over_1px": big, "images": len(names)}
    out["hardware_check"]["registration_la_vs_cloud_logs"] = repro
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.final / "d4_labelfree.json"
    args.final.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n")
    # D5 clean cost in its own folder, with the cloud's committed numbers next to it
    d5_dir = args.final.parent / "d5_clean"
    d5_dir.mkdir(parents=True, exist_ok=True)
    d5 = {"decision": "D5 clean-image cost of ECC registration with a label-free ECC (EXPLORATORY, run after the formal results were known)",
          "definition": cloud_clean["definition"], "machine": out["machine"],
          "this_machine": out["d5_clean"],
          "cloud_label_assisted": {v: {s_: {k: e[k] for k in ("f1_clean_unregistered", "f1_clean_registered", "clean_cost_points", "clean_cost_ci95")}
                                       for s_, e in cloud_clean["versions"][v].items()} for v in cloud_clean["versions"]},
          "variant_names": {"ecc_la": "ECC, label-assisted (registered)", "ecc_lf": "ECC, label-free", "reject_la": "ECC + 32 px rejection, label-assisted",
                            "reject_lf": "ECC + 32 px rejection, label-free"},
          "clean_registration": out["registration"]["la"]["clean_counts"] and {k: out["registration"][k]["clean_counts"] for k in KINDS}}
    (d5_dir / "d5_clean_labelfree.json").write_text(json.dumps(d5, indent=2) + "\n")
    # raw material, so the statistics can be recomputed without the models
    serial = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in registrations.items()}
    with gzip.open(args.final / "registrations.json.gz", "wt") as stream:
        json.dump(serial, stream)
    for model in args.models:
        arrays = {}
        for (condition, n), entry in infers[model].items():
            for variant in variants:
                for key in ("clean_cm", "raw_cm", "registered_cm"):
                    arrays[f"{condition}|{variant}|{key}|{n}"] = entry[variant][key]
        np.savez_compressed(args.final / f"per_image_confusions_{model}.npz", **arrays)
    cond = ("T16", "R2", "S1.02")
    for model in args.models:
        for variant in variants:
            print(model, variant, {c: (round(out["variants"][model][variant][c]["Rec"]["point"], 3),
                                       [round(x, 3) for x in out["variants"][model][variant][c]["Rec"]["ci95"]] if out["variants"][model][variant][c]["Rec"]["ci95"] else None)
                                   for c in cond if c in out["variants"][model][variant]})
        print(model, "d5", {v: round(d["clean_cost_points"], 4) for v, d in out["d5_clean"][model].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="work folder with registrations.pkl and infer_*.pkl")
    p.add_argument("--final", type=Path, required=True, help="folder for the JSON result")
    p.add_argument("--v7", type=Path, required=True)
    p.add_argument("--cloud-d4", type=Path, required=True, help="analysis/formal/d4_exact")
    p.add_argument("--cloud-f4", type=Path, required=True, help="cloud_runs/results/f4")
    p.add_argument("--models", nargs="+", default=["bit_seed0", "bit_seed1"])
    p.set_defaults(func=stage_analyze)
    for stage in ("register", "infer"):
        p = sub.add_parser(stage)
        p.add_argument("--data", type=Path, required=True, help="levir_1024/test")
        p.add_argument("--valid", type=Path, required=True, help="common valid masks (valid_v3p)")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--limit", type=int, help="smoke test: first N originals")
        p.add_argument("--conditions", nargs="+", help="default: clean + the 13 perturbed conditions")
        if stage == "register":
            p.add_argument("--v7", type=Path, required=True)
            p.add_argument("--workers", type=int, default=10)
            p.set_defaults(func=stage_register)
        else:
            p.add_argument("--model", choices=sorted(MODELS), required=True)
            p.add_argument("--device", default="mps")
            p.add_argument("--check-conditions", nargs="+", default=["clean", "T16", "R2", "S1.02"],
                           help="conditions whose raw predictions are compared with the stored cloud predictions (hardware check)")
            p.add_argument("--seed0-results", type=Path, help="folder with v3p_own_* (cloud predictions, hardware check)")
            p.add_argument("--seed1-pred", type=Path, help="folder with v3p_bit_seed1_* predictions (hardware check)")
            p.set_defaults(func=stage_infer)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
