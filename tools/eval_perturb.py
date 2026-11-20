#!/usr/bin/env python3
"""BIT inference with per-tile confusion matrices and 1-bit prediction PNGs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "third_party" / "BIT_CD"
sys.path.insert(0, str(BIT))


def metrics(cm):
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
            "oa": (tp + tn) / cm.sum() if cm.sum() else 0.0}


def confusion(pred, label, valid):
    gt = label == 255
    if not set(np.unique(label).tolist()) <= {0, 255}:
        raise ValueError("label must contain only 0 and 255")
    use = valid.astype(bool)
    return np.array([[np.count_nonzero(use & ~gt & ~pred), np.count_nonzero(use & ~gt & pred)],
                     [np.count_nonzero(use & gt & ~pred), np.count_nonzero(use & gt & pred)]], dtype=np.int64)


def tensor_image(image, torch):
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255).sub_(0.5).div_(0.5)


def forward_pair(net, a, b, swap_inputs=False):
    """Model call; with swap_inputs the two time phases are fed in reverse order (B1 test)."""
    return net(b, a) if swap_inputs else net(a, b)


def tile_from_origin(name):
    stem, row, col = Path(name).stem.rsplit("_", 2)
    row, col = int(row), int(col)
    if row not in range(4) or col not in range(4):
        raise ValueError(f"bad tile name: {name}")
    return f"{stem}.png", row, col


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="levir_256")
    parser.add_argument("--split", default="test")
    parser.add_argument("--b-dir", type=Path, help="condition/B at 1024 resolution; omit for clean V2")
    parser.add_argument("--a-dir", type=Path, help="condition/B output containing perturbed A at 1024 resolution")
    parser.add_argument("--label-dir", type=Path, help="warped labels at 1024 resolution for P3")
    parser.add_argument("--valid-dir", type=Path, help="common 1024 valid masks; omit for full-image V2")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--net", default="base_transformer_pos_s4_dd8_dedim8")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--swap-inputs", action="store_true",
                        help="B1: feed (B, A) instead of (A, B); labels, valid masks and scoring unchanged")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.valid_dir and not (args.a_dir or args.b_dir or args.label_dir):
        raise ValueError("--valid-dir requires a 1024-resolution input")
    names = (args.data / "list" / f"{args.split}.txt").read_text().splitlines()
    if not names or len(names) != len(set(names)):
        raise ValueError("empty or duplicate tile list")
    import torch
    from models.networks import define_G

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    # Keep BIT's exact architecture; only the checkpoint comes from outside this script.
    net = define_G(argparse.Namespace(net_G=args.net, pretrained_backbone=False), gpu_ids=[])
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["model_G_state_dict"])
    net.to(device).eval()
    args.output.mkdir(parents=True)
    (args.output / "pred").mkdir()
    cms = []
    origins = []
    a_cache = b_cache = label_cache = valid_cache = None
    cache_name = None
    with torch.inference_mode():
        for index, name in enumerate(names):
            if args.a_dir or args.b_dir or args.label_dir:
                origin, row, col = tile_from_origin(name)
                if origin != cache_name:
                    if args.a_dir:
                        with Image.open(args.a_dir / origin) as image:
                            a_cache = image.convert("RGB").copy()
                    if args.b_dir:
                        with Image.open(args.b_dir / origin) as image:
                            b_cache = image.convert("RGB").copy()
                    if args.label_dir:
                        with Image.open(args.label_dir / origin) as image:
                            label_cache = np.asarray(image.convert("L")).copy()
                    if args.valid_dir:
                        with Image.open(args.valid_dir / origin) as image:
                            valid_cache = np.asarray(image.convert("L"))
                    else:
                        valid_cache = np.ones((1024, 1024), dtype=np.uint8)
                    cache_name = origin
                box = (col * 256, row * 256, (col + 1) * 256, (row + 1) * 256)
                if args.a_dir:
                    a = tensor_image(a_cache.crop(box), torch).unsqueeze(0).to(device)
                else:
                    with Image.open(args.data / "A" / name) as image:
                        a = tensor_image(image, torch).unsqueeze(0).to(device)
                if args.b_dir:
                    b = tensor_image(b_cache.crop(box), torch).unsqueeze(0).to(device)
                else:
                    with Image.open(args.data / "B" / name) as image:
                        b = tensor_image(image, torch).unsqueeze(0).to(device)
                if args.label_dir:
                    label = label_cache[row * 256:(row + 1) * 256, col * 256:(col + 1) * 256]
                else:
                    with Image.open(args.data / "label" / name) as image:
                        label = np.asarray(image)
                valid = valid_cache[row * 256:(row + 1) * 256, col * 256:(col + 1) * 256]
            else:
                origin = Path(name).stem
                with Image.open(args.data / "A" / name) as image:
                    a = tensor_image(image, torch).unsqueeze(0).to(device)
                with Image.open(args.data / "B" / name) as image:
                    b = tensor_image(image, torch).unsqueeze(0).to(device)
                with Image.open(args.data / "label" / name) as image:
                    label = np.asarray(image)
                valid = np.ones((256, 256), dtype=np.uint8)
            pred = forward_pair(net, a, b, args.swap_inputs).argmax(1).squeeze(0).cpu().numpy().astype(bool)
            if pred.shape != label.shape or valid.shape != label.shape:
                raise ValueError(f"shape mismatch at {name}")
            cms.append(confusion(pred, label, valid))
            origins.append(origin)
            Image.fromarray((pred.astype(np.uint8) * 255)).convert("1").save(args.output / "pred" / name)
            if (index + 1) % 100 == 0:
                print(f"{index + 1}/{len(names)}", flush=True)
    cm_array = np.stack(cms)
    np.savez_compressed(args.output / "cm_per_image.npz", names=np.array(names), originals=np.array(origins), cm=cm_array)
    total = cm_array.sum(axis=0)
    with args.checkpoint.open("rb") as stream:
        import hashlib
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"split": args.split, "net": args.net, "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": checkpoint_sha256,
              "git_revision": subprocess.run(["git", "-C", str(BIT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
              "valid_pixels": int(total.sum()), "confusion_matrix": total.tolist(), "metrics": metrics(total)}
    if args.swap_inputs:
        result["swap_inputs"] = True
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
