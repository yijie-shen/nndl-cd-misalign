#!/usr/bin/env python3
"""Zero-shot S2Looking evaluation of the S-stack models (exploratory, added after all results were known).

The R-stack S2Looking results (Fig. 8, L9) cover only the official BIT weights and the fine-tuned
models of the member who built the R stack. This script runs the five S-stack models (BIT seed 0/1, Base CNN, AUG8, AUG16) and,
as an anchor, the official BIT weights on the 1000 S2Looking test pairs, reference B, no shift.

Two protocols are computed from the same run:
  S  sixteen non-overlapping 256 px tiles of the 1024 px pair, scored on the whole frame
     (how the S-stack models are evaluated everywhere else in the report);
  R  320 px inputs with a 32 px halo padded with 128, central 256 px kept, scored on [32, 992)^2
     (the R-stack protocol of Fig. 8; the official-weights row must reproduce L9's 2.68% there).
Pixel counts (tn, fp, fn, tp) are stored per image at thresholds 0.1..0.9 on p(change)
(threshold 0.5 equals argmax). No threshold is selected. Inference in 32-bit floating point.

Data: the official S2Looking repository copy (test/Image1 = A, test/Image2 = B, test/label = change mask).
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "BIT_CD"))

MODELS = {
    "official": ("third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt", "base_transformer_pos_s4_dd8_dedim8", None),
    "bit_seed0": ("results/v5_download/best_ckpt.pt", "base_transformer_pos_s4_dd8",
                  "d946ece69afd6a35b9d3c5c613bfd4ccfd21664db1649e51c73a60b5d42afaee"),
    "bit_seed1": ("../cloud_ops/results/f2_bit_seed1/checkpoints/f2_bit_seed1/best_ckpt.pt", "base_transformer_pos_s4_dd8",
                  "6555a7540c749b3919c20a9ff46b711e268fbbae3a511518fa3889cbe798a8c3"),
    "base_cnn": ("../cloud_ops/results/f1_base_seed0/checkpoints/f1_base_seed0/best_ckpt.pt", "base_resnet18",
                 "f52cec5c5424eb19e44629f0e153ae0b72863da29722282ae3211cbc837aa396"),
    "aug8": ("../cloud_ops/results/f3_aug8/checkpoints/f3_bit_aug8_seed0/best_ckpt.pt", "base_transformer_pos_s4_dd8",
             "ff9043725d37d06ce695bc8e6b243a15ef5a50ebb214b5df072e664c8298d3c6"),
    "aug16": ("../cloud_ops/results/f3_aug16/checkpoints/f3_bit_aug16_seed0/best_ckpt.pt", "base_transformer_pos_s4_dd8",
              "fa4245a5f99f7d0581cc492d8a407b42809f1272a357db51ee90298ebeb73d9a"),
}
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CUTS = [math.log(t / (1 - t)) for t in THRESHOLDS]          # p1 > t  <=>  logit1 - logit0 > log(t/(1-t))
HALO, CORE = 32, 256


def load_net(model, device):
    import torch
    from models.networks import define_G
    rel, net_name, expected = MODELS[model]
    path = ROOT / rel
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"{model}: checkpoint SHA256 {digest} differs from the registered one")
    net = define_G(argparse.Namespace(net_G=net_name, pretrained_backbone=False), gpu_ids=[])
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["model_G_state_dict"])
    return net.to(device).eval(), digest


def counts(diff, label, valid):
    """diff: (H, W) logit1 - logit0; returns (9, 4) counts tn, fp, fn, tp inside valid."""
    y = label[valid]
    d = diff[valid]
    out = np.empty((len(CUTS), 4), np.int64)
    for k, cut in enumerate(CUTS):
        p = d > cut
        tp = int(np.count_nonzero(p & y)); fp = int(np.count_nonzero(p & ~y)); fn = int(np.count_nonzero(~p & y))
        out[k] = (y.size - tp - fp - fn, fp, fn, tp)
    return out


def run(model, args):
    import torch
    device = torch.device(args.device)
    net, digest = load_net(model, device)
    root = args.test_root
    names = sorted(p.name for p in (root / "Image1").glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    s_counts = np.zeros((len(names), len(CUTS), 4), np.int64)
    r_counts = np.zeros_like(s_counts)
    s_valid = np.ones((1024, 1024), bool)
    r_valid = np.zeros((1024, 1024), bool)
    r_valid[HALO:1024 - HALO, HALO:1024 - HALO] = True
    started = time.time()

    def norm(x):
        return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1).to(device)

    with torch.inference_mode():
        for i, name in enumerate(names):
            a = np.asarray(Image.open(root / "Image1" / name).convert("RGB"))
            b = np.asarray(Image.open(root / "Image2" / name).convert("RGB"))
            label = np.asarray(Image.open(root / "label" / name).convert("L")) > 0
            assert a.shape == b.shape == (1024, 1024, 3) and label.shape == (1024, 1024)
            # S protocol: 16 non-overlapping 256 px tiles
            ta = np.stack([a[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] for r in range(4) for c in range(4)])
            tb = np.stack([b[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] for r in range(4) for c in range(4)])
            logits = net(norm(ta), norm(tb)).float()
            d = (logits[:, 1] - logits[:, 0]).cpu().numpy()
            d = d.reshape(4, 4, 256, 256).transpose(0, 2, 1, 3).reshape(1024, 1024)
            s_counts[i] = counts(d, label, s_valid)
            # R protocol: 320 px input with 32 px halo padded with 128, keep the central 256 px
            pa = np.pad(a, ((HALO, HALO), (HALO, HALO), (0, 0)), constant_values=128)
            pb = np.pad(b, ((HALO, HALO), (HALO, HALO), (0, 0)), constant_values=128)
            ha = np.stack([pa[r * 256:r * 256 + 320, c * 256:c * 256 + 320] for r in range(4) for c in range(4)])
            hb = np.stack([pb[r * 256:r * 256 + 320, c * 256:c * 256 + 320] for r in range(4) for c in range(4)])
            logits = net(norm(ha), norm(hb)).float()[:, :, HALO:HALO + CORE, HALO:HALO + CORE]
            d = (logits[:, 1] - logits[:, 0]).cpu().numpy()
            d = d.reshape(4, 4, 256, 256).transpose(0, 2, 1, 3).reshape(1024, 1024)
            r_counts[i] = counts(d, label, r_valid)
            if (i + 1) % 100 == 0 or i + 1 == len(names):
                print(f"  {model}: {i + 1}/{len(names)} pairs, {time.time() - started:.0f} s", flush=True)
    return names, digest, s_counts, r_counts, time.time() - started


def summarize(c, rng_draws):
    tot = c.sum(0).astype(float)                               # (9, 4)
    tn, fp, fn, tp = tot.T
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=tp + fn > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=2 * tp + fp + fn > 0)
    half = THRESHOLDS.index(0.5)
    s = c[:, half][rng_draws].sum(1)                            # bootstrap over images
    boot = 2 * s[:, 3] / np.maximum(2 * s[:, 3] + s[:, 1] + s[:, 2], 1)
    return {"precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
            "f1_at_0.5": float(f1[half]), "f1_at_0.5_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "recall_at_0.5": float(rec[half]), "recall_at_0.1": float(rec[0]), "precision_at_0.1": float(prec[0]),
            "max_f1_over_thresholds_descriptive": float(f1.max()),
            "label_positive_fraction": float((tp[0] + fn[0]) / tot[0].sum())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-root", type=Path, default=ROOT / "data/s2looking_repo/S2Looking/S2Looking/test")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        target = args.output / f"{model}.npz"
        if target.exists():
            print(f"skip {model} (exists)")
            continue
        names, digest, s_counts, r_counts, seconds = run(model, args)
        np.savez_compressed(target, names=np.array(names), thresholds=np.array(THRESHOLDS),
                            s_protocol=s_counts, r_protocol=r_counts)
        (args.output / f"{model}.meta.json").write_text(json.dumps(
            {"model": model, "checkpoint": MODELS[model][0], "net_G": MODELS[model][1], "checkpoint_sha256": digest,
             "pairs": len(names), "seconds": seconds, "device": args.device, "precision": "fp32"}, indent=2) + "\n")
    # summary over all models present
    draws = None
    out = {"analysis": "S2Looking zero-shot, S-stack models (exploratory, added after the results were known)",
           "condition": "reference B, no shift, A=Image1, B=Image2, label=test/label>0",
           "thresholds": list(THRESHOLDS), "bootstrap": "2000 resamples over images, seed 2026, F1 at 0.5",
           "note": "No threshold is selected. S protocol: 16 non-overlapping 256 px tiles, whole frame. "
                   "R protocol: 32 px halo (pad 128), scored on [32, 992)^2, as in Fig. 8 / L9.",
           "models": {}}
    for model in MODELS:
        target = args.output / f"{model}.npz"
        if not target.exists():
            continue
        with np.load(target) as z:
            if draws is None:
                draws = np.random.default_rng(2026).integers(0, len(z["names"]), (2000, len(z["names"])))
            out["models"][model] = {"S": summarize(z["s_protocol"], draws), "R": summarize(z["r_protocol"], draws)}
    (args.output / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for model, e in out["models"].items():
        print(f"{model:10s} S: F1@0.5 {e['S']['f1_at_0.5'] * 100:5.2f}  rec@0.1 {e['S']['recall_at_0.1'] * 100:5.2f}  "
              f"maxF1 {e['S']['max_f1_over_thresholds_descriptive'] * 100:5.2f} | "
              f"R: F1@0.5 {e['R']['f1_at_0.5'] * 100:5.2f}  rec@0.1 {e['R']['recall_at_0.1'] * 100:5.2f}  "
              f"labelpos {e['R']['label_positive_fraction']:.6f}")


if __name__ == "__main__":
    main()
