#!/usr/bin/env python3
"""Deterministic 1024-pixel B-only perturbations and common valid masks."""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


SEED = 2026
CONDITIONS = ["clean"] + [f"T{d}" for d in (1, 2, 4, 8, 16)] + [f"R{d}" for d in (0.5, 1, 2)] + [f"S{d}" for d in (1.01, 1.02)] + [f"L{d}" for d in (2, 4, 8)]


def image_seed(name):
    return int.from_bytes(hashlib.sha256(f"{SEED}:{name}".encode()).digest()[:8], "little")


def image_parameters(name):
    rng = np.random.default_rng(image_seed(name))
    angle = float(rng.uniform(0, 2 * math.pi))
    rotation_sign = int(rng.choice([-1, 1]))
    grid = rng.normal(size=(9, 9, 2)).astype(np.float32)
    grid /= np.max(np.linalg.norm(grid, axis=2))
    return angle, rotation_sign, grid


def transform(image, condition, params):
    """Return warped RGB image and a one-pixel-eroded valid mask."""
    h, w = image.shape[:2]
    if condition == "clean":
        return image.copy(), np.full((h, w), 255, dtype=np.uint8), {"kind": "clean"}
    angle, sign, grid = params
    source_valid = np.full((h, w), 255, dtype=np.uint8)
    if condition.startswith("T"):
        d = float(condition[1:])
        dx, dy = d * math.cos(angle), d * math.sin(angle)
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        meta = {"kind": "translation", "pixels": d, "direction_rad": angle, "dx": dx, "dy": dy, "matrix": matrix.tolist()}
    elif condition.startswith("R"):
        degrees = sign * float(condition[1:])
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), degrees, 1)
        meta = {"kind": "rotation", "degrees": degrees, "matrix": matrix.tolist()}
    elif condition.startswith("S"):
        scale = float(condition[1:])
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), 0, scale)
        meta = {"kind": "scale", "scale": scale, "matrix": matrix.tolist()}
    else:
        amplitude = float(condition[1:])
        field = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        field *= amplitude / np.max(np.linalg.norm(field, axis=2))
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        # remap takes destination-to-source coordinates; negative field moves content in the field direction.
        map_x, map_y = xx - field[:, :, 0], yy - field[:, :, 1]
        warped = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.remap(source_valid, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        meta = {"kind": "local", "max_displacement": amplitude, "control_grid": grid.tolist(), "interpolation": "bicubic"}
        return warped, cv2.erode(valid, np.ones((3, 3), np.uint8)), meta
    warped = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpAffine(source_valid, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, cv2.erode(valid, np.ones((3, 3), np.uint8)), meta


def inverse_affine(image, matrix):
    matrix = cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))
    h, w = image.shape[:2]
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def preview(a_dir, b_dir, output, names):
    output.mkdir(parents=True, exist_ok=True)
    sample = np.random.default_rng(SEED).choice(len(names) * 16, size=20, replace=False)
    for condition in CONDITIONS:
        tiles = []
        for index in sample:
            name = names[int(index) // 16]
            with Image.open(a_dir / name) as a_image, Image.open(b_dir / condition / "B" / name) as b_image:
                a = np.asarray(a_image.convert("RGB"))
                b = np.asarray(b_image.convert("RGB"))
            tile = int(index) % 16
            y, x = (tile // 4) * 256, (tile % 4) * 256
            a, b = a[y:y + 256, x:x + 256], b[y:y + 256, x:x + 256]
            edges = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 75, 150) > 0
            b = b.copy()
            b[edges] = [255, 0, 0]
            tiles.append(b)
        canvas = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 20, 4)])
        Image.fromarray(canvas).save(output / f"{condition}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b-dir", type=Path, required=True, help="levir_1024/test/B")
    parser.add_argument("--output", type=Path, required=True, help="instance-local perturb_1024")
    parser.add_argument("--params", type=Path, required=True, help="persistent params directory")
    parser.add_argument("--manifest", type=Path, required=True, help="persistent sha256 manifest")
    parser.add_argument("--reference", choices=("A", "B"), default="A",
                        help="unchanged image frame; B when perturbing A for P2")
    parser.add_argument("--a-dir", type=Path, help="generate 20 visual checks per condition")
    parser.add_argument("--preview-dir", type=Path)
    parser.add_argument("--limit", type=int, help="local smoke test only")
    args = parser.parse_args()
    if bool(args.a_dir) != bool(args.preview_dir):
        raise ValueError("--a-dir and --preview-dir must be provided together")
    if args.output.exists():
        raise FileExistsError(f"instance-local output already exists: {args.output}")
    params_preexisting = args.params.exists()
    names = sorted(p.name for p in args.b_dir.glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    elif len(names) != 128:
        raise ValueError(f"expected 128 test originals, got {len(names)}")
    if args.a_dir and len(names) < 20:
        raise ValueError("visual contact sheets require at least 20 originals")
    args.output.mkdir(parents=True)
    args.params.mkdir(parents=True, exist_ok=True)
    for condition in CONDITIONS:
        (args.output / condition / "B").mkdir(parents=True)
        (args.output / condition / "valid").mkdir()
        (args.params / condition).mkdir(exist_ok=True)
    (args.output / "valid_common").mkdir()
    try:
        for name in names:
            with Image.open(args.b_dir / name) as image:
                b = np.asarray(image.convert("RGB"))
            if b.shape != (1024, 1024, 3):
                raise ValueError(f"wrong image shape for {name}: {b.shape}")
            params = image_parameters(name)
            common = np.full(b.shape[:2], 255, dtype=np.uint8)
            for condition in CONDITIONS:
                warped, valid, meta = transform(b, condition, params)
                b_path = args.output / condition / "B" / name
                if condition == "clean":
                    shutil.copyfile(args.b_dir / name, b_path)
                else:
                    Image.fromarray(warped).save(b_path)
                Image.fromarray(valid).save(args.output / condition / "valid" / name)
                common = cv2.bitwise_and(common, valid)
                meta.update({"condition": condition, "name": name, "seed": SEED, "reference": args.reference, "interpolation": "bilinear", "border": 0})
                param_path = args.params / condition / f"{Path(name).stem}.json"
                content = json.dumps(meta, sort_keys=True) + "\n"
                if param_path.exists() and param_path.read_text() != content:
                    raise ValueError(f"stored parameters differ: {param_path}")
                if not param_path.exists():
                    param_path.write_text(content)
            Image.fromarray(common).save(args.output / "valid_common" / name)
        if args.a_dir:
            preview(args.a_dir, args.output, args.preview_dir, names)
        paths = sorted(p for root in (args.output, args.params) for p in root.rglob("*") if p.is_file())
        lines = []
        for path in paths:
            prefix = "data" if args.output in path.parents else "params"
            root = args.output if prefix == "data" else args.params
            lines.append(f"{digest(path)}  {prefix}/{path.relative_to(root)}")
        manifest_content = "\n".join(lines) + "\n"
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        if args.manifest.exists() and args.manifest.read_text() != manifest_content:
            raise ValueError(f"regenerated SHA256 manifest differs: {args.manifest}")
        if not args.manifest.exists():
            args.manifest.write_text(manifest_content)
        print(f"generated {len(CONDITIONS)} conditions × {len(names)} originals; {len(lines)} hashes")
    except Exception:
        shutil.rmtree(args.output)
        if not params_preexisting:
            shutil.rmtree(args.params)
        raise


if __name__ == "__main__":
    main()
