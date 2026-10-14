#!/usr/bin/env python3
"""Offline V3-prime paired bootstrap and preregistered frame-share decision."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from analyze import assemble, error_breakdown, f1, load_cm
from make_perturb import CONDITIONS


MODELS = ("own", "author")
PROTOCOLS = ("P1", "P2", "P3")
TRANSLATIONS = ("T1", "T2", "T4", "T8", "T16")


def group_dir(root, author_p1, model, protocol, condition):
    if model == "author" and protocol == "P1":
        return author_p1 / f"v3_{condition}"
    return root / f"v3p_{model}_{protocol}_{condition}"


def per_original(path, expected_names=None, expected_originals=None):
    names, originals, cm = load_cm(path / "cm_per_image.npz")
    if expected_names is not None and (not np.array_equal(names, expected_names) or
                                       not np.array_equal(originals, expected_originals)):
        raise ValueError(f"tile identities/order differ: {path}")
    unique = np.unique(originals)
    if len(names) != 2048 or len(unique) != 128:
        raise ValueError(f"expected 2048 tiles in 128 originals: {path}")
    grouped = np.stack([cm[originals == name].sum(axis=0) for name in unique])
    return names, originals, grouped


def summaries(groups, draw):
    output = {}
    for model in MODELS:
        clean = groups[(model, "P1", "clean")]
        clean_boot = f1(clean[draw].sum(axis=1)) * 100
        clean_point = float(f1(clean.sum(axis=0)) * 100)
        model_out = {"clean_f1": clean_point, "protocols": {}}
        for protocol in PROTOCOLS:
            protocol_out = {}
            for condition in CONDITIONS:
                cm = groups[(model, protocol, condition)]
                samples = f1(cm[draw].sum(axis=1)) * 100
                point = float(f1(cm.sum(axis=0)) * 100)
                losses = clean_boot - samples
                protocol_out[condition] = {"f1": point, "f1_ci95": np.quantile(samples, [.025, .975]).tolist(),
                                           "loss": clean_point - point,
                                           "loss_ci95": np.quantile(losses, [.025, .975]).tolist()}
            model_out["protocols"][protocol] = protocol_out
        fs_out = {}
        for condition in ("T4", "T8"):
            p1 = groups[(model, "P1", condition)]
            p2 = groups[(model, "P2", condition)]
            l1 = clean_point - float(f1(p1.sum(axis=0)) * 100)
            l2 = clean_point - float(f1(p2.sum(axis=0)) * 100)
            if l1 == 0:
                raise ValueError(f"zero P1 loss at {condition}; FS undefined")
            clean_samples = f1(clean[draw].sum(axis=1)) * 100
            p1_samples = f1(p1[draw].sum(axis=1)) * 100
            p2_samples = f1(p2[draw].sum(axis=1)) * 100
            denominator = clean_samples - p1_samples
            valid = np.abs(denominator) > 1e-9
            values = ((clean_samples[valid] - p1_samples[valid]) -
                      (clean_samples[valid] - p2_samples[valid])) / denominator[valid]
            if len(values) < 1900:
                raise ValueError(f"unstable bootstrap FS at {model}/{condition}: {len(values)}/2000")
            fs_out[condition] = {"point": (l1 - l2) / l1,
                                 "ci95": np.quantile(values, [.025, .975]).tolist(),
                                 "valid_bootstrap_draws": len(values)}
        model_out["FS"] = fs_out
        asymmetry = {}
        for condition in CONDITIONS:
            p2 = groups[(model, "P2", condition)]
            p3 = groups[(model, "P3", condition)]
            s2 = f1(p2[draw].sum(axis=1)) * 100
            s3 = f1(p3[draw].sum(axis=1)) * 100
            diff = s2 - s3  # L_P3 - L_P2
            asymmetry[condition] = {"point": float(f1(p2.sum(axis=0)) * 100 - f1(p3.sum(axis=0)) * 100),
                                    "ci95": np.quantile(diff, [.025, .975]).tolist()}
        model_out["L_P3_minus_L_P2"] = asymmetry
        onset = None
        for condition in TRANSLATIONS:
            item = model_out["protocols"]["P2"][condition]
            if item["loss"] >= 2 and not item["loss_ci95"][0] <= 0 <= item["loss_ci95"][1]:
                onset = condition
                break
        model_out["P2_translation_loss_onset"] = onset
        output[model] = model_out
    fs = output["own"]["FS"]["T8"]
    if fs["point"] >= .5 and fs["ci95"][0] > 0:
        verdict = "frame_factor_dominant"
    elif fs["point"] >= .2 and fs["ci95"][0] > 0:
        verdict = "frame_factor_partial"
    else:
        verdict = "frame_factor_not_dominant"
    output["preregistered_v3p_decision"] = verdict
    return output


def mean_displacement(params_root, valid_dir, names):
    output = {"clean": 0.0}
    yy, xx = np.indices((1024, 1024), dtype=np.float32)
    for condition in CONDITIONS[1:]:
        total, pixels = 0.0, 0
        for name in names:
            with Image.open(valid_dir / name) as image:
                valid = np.asarray(image.convert("L")) > 0
            meta = json.loads((params_root / condition / f"{Path(name).stem}.json").read_text())
            if meta["kind"] == "local":
                field = cv2.resize(np.asarray(meta["control_grid"], np.float32), (1024, 1024),
                                   interpolation=cv2.INTER_CUBIC)
                field *= float(meta["max_displacement"]) / np.max(np.linalg.norm(field, axis=2))
                magnitude = np.linalg.norm(field, axis=2)
            else:
                matrix = np.asarray(meta["matrix"], np.float32)
                dx = (matrix[0, 0] - 1) * xx + matrix[0, 1] * yy + matrix[0, 2]
                dy = matrix[1, 0] * xx + (matrix[1, 1] - 1) * yy + matrix[1, 2]
                magnitude = np.hypot(dx, dy)
            total += float(magnitude[valid].sum())
            pixels += int(valid.sum())
        output[condition] = total / pixels
    return output


def backshift_p1(root, params_root, labels, valid_dir, names):
    result = {}
    for model in MODELS:
        by_condition = {}
        for condition in TRANSLATIONS:
            cm = np.zeros((2, 2), np.int64)
            pixels = 0
            for name in names:
                pred = assemble(root[(model, condition)] / "pred", name).astype(np.uint8)
                with Image.open(labels / name) as image:
                    gt = np.asarray(image.convert("L")) == 255
                with Image.open(valid_dir / name) as image:
                    valid = np.asarray(image.convert("L")) > 0
                meta = json.loads((params_root / condition / f"{Path(name).stem}.json").read_text())
                inv = cv2.invertAffineTransform(np.asarray(meta["matrix"], np.float32))
                shifted_pred = cv2.warpAffine(pred, inv, (1024, 1024), flags=cv2.INTER_NEAREST) > 0
                shifted_valid = cv2.warpAffine(valid.astype(np.uint8), inv, (1024, 1024),
                                               flags=cv2.INTER_NEAREST) > 0
                use = valid & shifted_valid
                cm += [[np.count_nonzero(use & ~gt & ~shifted_pred), np.count_nonzero(use & ~gt & shifted_pred)],
                       [np.count_nonzero(use & gt & ~shifted_pred), np.count_nonzero(use & gt & shifted_pred)]]
                pixels += int(use.sum())
            by_condition[condition] = {"f1": float(f1(cm) * 100), "valid_pixels": pixels}
        result[model] = by_condition
    return result


def plot(output, displacement, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, model in zip(axes, MODELS):
        for protocol in PROTOCOLS:
            rows = output[model]["protocols"][protocol]
            conditions = sorted(CONDITIONS, key=lambda c: displacement[c])
            x = np.asarray([displacement[c] for c in conditions])
            y = np.asarray([rows[c]["f1"] for c in conditions])
            lo = np.asarray([rows[c]["f1_ci95"][0] for c in conditions])
            hi = np.asarray([rows[c]["f1_ci95"][1] for c in conditions])
            ax.plot(x, y, marker="o", markersize=3, label=protocol)
            ax.fill_between(x, lo, hi, alpha=.12)
        back = output["P1_backshift"][model]
        ax.plot([displacement[c] for c in TRANSLATIONS], [back[c]["f1"] for c in TRANSLATIONS],
                "k--", marker="x", label="P1 backshift")
        ax.set(title=model, xlabel="Mean displacement in common valid area (px)",
               ylabel="Change-class F1 (points)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--author-p1", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    groups = {}
    expected_names = expected_originals = None
    paths = {}
    for model in MODELS:
        for protocol in PROTOCOLS:
            for condition in CONDITIONS:
                path = group_dir(args.results, args.author_p1, model, protocol, condition)
                names, originals, grouped = per_original(path, expected_names, expected_originals)
                expected_names, expected_originals = names, originals
                groups[(model, protocol, condition)] = grouped
                if protocol == "P1":
                    paths[(model, condition)] = path
            if not np.array_equal(groups[(model, protocol, "clean")], groups[(model, "P1", "clean")]):
                raise ValueError(f"clean condition differs across protocols: {model}/{protocol}")
    rng = np.random.default_rng(2026)
    draw = rng.integers(0, 128, size=(2000, 128))
    output = summaries(groups, draw)
    original_names = np.unique(originals).tolist()
    output["mean_displacement_px"] = mean_displacement(args.params, args.valid, original_names)
    output["P1_backshift"] = backshift_p1(paths, args.params, args.labels, args.valid, original_names)
    output["own"]["P2_error_breakdown"] = error_breakdown(
        args.results, args.labels, args.valid, original_names, prefix="v3p_own_P2_")
    output["bootstrap"] = {"seed": 2026, "draws": 2000, "clusters": 128}
    args.output.mkdir(parents=True)
    (args.output / "analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    plot(output, output["mean_displacement_px"], args.output / "v3p_mean_displacement.png")
    print(json.dumps({"decision": output["preregistered_v3p_decision"],
                      "own_FS_T8": output["own"]["FS"]["T8"]}, indent=2))


if __name__ == "__main__":
    main()
