#!/usr/bin/env python3
"""Verify LEVIR archives and build BIT's non-overlapping 256-pixel split."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


MD5 = {
    "train": "a638e71f480628652dea78d8544307e4",
    "val": "f7b857978524f9aa8c3bf7f94e3047a4",
    "test": "07d5dd89e46f5c1359e2eca746989ed9",
}
EXPECTED = {"train": 445, "val": 64, "test": 128}


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_checked(archive, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                member_path = Path(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts or member.is_dir() and member.filename.startswith("/"):
                    raise ValueError(f"unsafe zip member: {member.filename}")
            zf.extractall(tmp)
        parents = []
        for a_dir in tmp.rglob("A"):
            if a_dir.is_dir() and (a_dir.parent / "B").is_dir() and (a_dir.parent / "label").is_dir():
                parents.append(a_dir.parent)
        if len(parents) != 1:
            raise ValueError(f"expected one A/B/label triplet in {archive}, found {len(parents)}")
        target.mkdir(parents=True, exist_ok=True)
        for kind in ("A", "B", "label"):
            shutil.move(str(parents[0] / kind), str(target / kind))


def image_paths(folder):
    paths = {p.name: p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
    if len(paths) != len([p for p in folder.iterdir() if p.is_file()]):
        raise ValueError(f"non-PNG files in {folder}")
    return paths


def audit_split(split, root, patch_root):
    paths = {kind: image_paths(root / kind) for kind in ("A", "B", "label")}
    names = set(paths["A"])
    if names != set(paths["B"]) or names != set(paths["label"]):
        raise ValueError(f"A/B/label filenames do not match in {split}")
    if len(names) != EXPECTED[split]:
        raise ValueError(f"{split}: expected {EXPECTED[split]} originals, got {len(names)}")
    rows = []
    tile_names = []
    changed = total = 0
    component_areas = []
    label_value_counts = {0: 0, 156: 0, 254: 0, 255: 0}
    for name in sorted(names):
        arrays = {}
        for kind in ("A", "B", "label"):
            with Image.open(paths[kind][name]) as image:
                if image.size != (1024, 1024) or image.mode != ("RGB" if kind != "label" else "L"):
                    raise ValueError(f"bad size/mode: {paths[kind][name]} {image.size} {image.mode}")
                arrays[kind] = np.asarray(image)
        values, counts = np.unique(arrays["label"], return_counts=True)
        if not set(values.tolist()) <= label_value_counts.keys():
            raise ValueError(f"unexpected label values: {paths['label'][name]} {values.tolist()}")
        for value, count in zip(values, counts):
            label_value_counts[int(value)] += int(count)
        foreground = (arrays["label"] == 255).astype(np.uint8)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
        areas = stats[1:n_labels, cv2.CC_STAT_AREA].astype(int).tolist()
        component_areas.extend(areas)
        count = int(foreground.sum())
        changed += count
        total += foreground.size
        rows.append({"name": name, "change_pixels": count, "components": len(areas)})
        for row in range(4):
            for col in range(4):
                tile_name = f"{Path(name).stem}_{row}_{col}.png"
                y, x = row * 256, col * 256
                for kind in ("A", "B", "label"):
                    tile = arrays[kind][y:y + 256, x:x + 256]
                    if kind == "label":
                        tile = (tile // 255 * 255).astype(np.uint8)
                    Image.fromarray(tile).save(patch_root / kind / tile_name)
                tile_names.append(tile_name)
    (patch_root / "list" / f"{split}.txt").write_text("\n".join(tile_names) + "\n")
    return {
        "originals": len(names), "tiles": len(tile_names),
        "change_pixels": changed, "all_pixels": total,
        "change_fraction": changed / total,
        "components": len(component_areas),
        "source_label_value_counts": {str(k): v for k, v in label_value_counts.items()},
        "component_area_quantiles": (np.quantile(component_areas, [0, .25, .5, .75, 1]).tolist()
                                     if component_areas else []),
        "component_area_histogram": np.histogram(component_areas, bins=[1, 4, 16, 64, 256, 1024, 4096, 1048577])[0].astype(int).tolist(),
        "images": rows,
    }, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True, help="directory with train.zip, val.zip, test.zip")
    parser.add_argument("--output", type=Path, required=True, help="instance-local data directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    originals = args.output / "levir_1024"
    patches = args.output / "levir_256"
    if patches.exists():
        raise FileExistsError(f"remove old output explicitly: {patches}")
    checksums = {}
    for split, expected in MD5.items():
        archive = args.raw / f"{split}.zip"
        actual = digest(archive, "md5")
        if actual != expected:
            raise ValueError(f"MD5 mismatch for {archive}: {actual} != {expected}")
        checksums[split] = actual
    for split in EXPECTED:
        if not (originals / split).exists():
            extract_checked(args.raw / f"{split}.zip", originals / split)
    for kind in ("A", "B", "label", "list"):
        (patches / kind).mkdir(parents=True)
    audit = {"source_md5": checksums, "splits": {}}
    all_names = set()
    try:
        for split in EXPECTED:
            result, names = audit_split(split, originals / split, patches)
            if all_names & names:
                raise ValueError(f"same original filename appears in multiple splits: {sorted(all_names & names)[:3]}")
            all_names |= names
            audit["splits"][split] = result
        if {s: audit["splits"][s]["tiles"] for s in EXPECTED} != {"train": 7120, "val": 1024, "test": 2048}:
            raise ValueError("tile counts differ from the preregistered values")
    except Exception:
        shutil.rmtree(patches)
        raise
    (args.output / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split, result in audit["splits"].items():
        fractions = [row["change_pixels"] / (1024 * 1024) for row in result["images"]]
        axes[0].hist(fractions, bins=20, alpha=.45, label=split)
        axes[1].plot([1, 4, 16, 64, 256, 1024, 4096], result["component_area_histogram"], marker="o", label=split)
    axes[0].set(xlabel="Changed-pixel fraction per original", ylabel="Images")
    axes[1].set(xlabel="Component area bin start (pixels)", ylabel="Components", xscale="log", yscale="symlog")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "eda_levir.png", dpi=160)
    plt.close(fig)
    print(json.dumps({s: {k: v for k, v in audit["splits"][s].items() if k != "images"} for s in EXPECTED}, indent=2))


if __name__ == "__main__":
    main()
