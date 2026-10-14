#!/usr/bin/env python3
"""Recompute author P1 confusion matrices if P3 shrinks the common valid region."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from analyze import assemble
from eval_perturb import confusion, metrics
from make_perturb import CONDITIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, required=True, help="root containing v3_<condition>")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    original_names = sorted(p.name for p in args.labels.glob("*.png"))
    if len(original_names) != 128:
        raise ValueError("expected 128 original labels")
    args.output.mkdir(parents=True)
    for condition in CONDITIONS:
        old = args.old / f"v3_{condition}"
        target = args.output / f"v3_{condition}"
        target.mkdir()
        (target / "pred").symlink_to((old / "pred").resolve(), target_is_directory=True)
        names, originals, cms = [], [], []
        for name in original_names:
            pred = assemble(old / "pred", name)
            with Image.open(args.labels / name) as image:
                label = np.asarray(image.convert("L"))
            with Image.open(args.valid / name) as image:
                valid = np.asarray(image.convert("L")) > 0
            for row in range(4):
                for col in range(4):
                    y, x = row * 256, col * 256
                    names.append(f"{Path(name).stem}_{row}_{col}.png")
                    originals.append(name)
                    cms.append(confusion(pred[y:y + 256, x:x + 256], label[y:y + 256, x:x + 256],
                                         valid[y:y + 256, x:x + 256]))
        cm = np.stack(cms)
        np.savez_compressed(target / "cm_per_image.npz", names=np.array(names),
                            originals=np.array(originals), cm=cm)
        (target / "metrics.json").write_text(json.dumps({"condition": condition,
            "source": str(old), "rescored_for_shared_valid": True,
            "valid_pixels": int(cm.sum()), "confusion_matrix": cm.sum(axis=0).tolist(),
            "metrics": metrics(cm.sum(axis=0))}, indent=2) + "\n")
    print("rescored 14 saved author P1 groups without inference")


if __name__ == "__main__":
    main()
