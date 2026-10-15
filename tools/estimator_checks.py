#!/usr/bin/env python3
"""Preregistered local CPU checks E1–E3 and sealed E4 rating sheets."""
import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from audit_whu import gray_tile, members, open_tiff
from label_frame import binary_label, estimate_shift, gray
from make_perturb import image_parameters


SEED = 2026
METHODS = ("ecc", "phase")
CONDITIONS = ("T2", "T4", "T8")


def rng_for(name, condition):
    seed = hashlib.sha256(f"{SEED}:{name}:{condition}".encode()).digest()
    return np.random.default_rng(int.from_bytes(seed[:8], "little"))


def photo(rgb, rng):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue_degrees = float(rng.uniform(-10, 10))
    hue = int(round(hue_degrees / 2))  # OpenCV hue is half degrees.
    hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + hue) % 180).astype(np.uint8)
    saturation = float(rng.uniform(.8, 1.2))
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * saturation, 0, 255).astype(np.uint8)
    changed = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)
    contrast, brightness = float(rng.uniform(.8, 1.2)), float(rng.uniform(.8, 1.2))
    changed = np.clip((changed - 127.5) * contrast + 127.5, 0, 255) * brightness
    changed = cv2.GaussianBlur(np.clip(changed, 0, 255).astype(np.uint8), (0, 0), 1)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(changed, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 50])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), {
        "hue_degrees": hue_degrees, "saturation": saturation, "contrast": contrast,
        "brightness": brightness, "blur_sigma": 1, "jpeg_quality": 50}


def scene(rgb, donor, rng):
    """Photo change plus 10–20% pasted scene and 5–10% shadow; no extra mask."""
    changed, meta = photo(rgb, rng)
    h, w = changed.shape[:2]
    pasted = np.zeros((h, w), np.uint8)
    target = rng.uniform(.10, .20)
    for _ in range(100):
        if pasted.mean() >= target:
            break
        rh, rw = int(rng.uniform(.10, .25) * h), int(rng.uniform(.10, .25) * w)
        y, x = int(rng.integers(0, h - rh + 1)), int(rng.integers(0, w - rw + 1))
        candidate = pasted.copy()
        candidate[y:y + rh, x:x + rw] = 1
        if candidate.mean() > .20:
            continue
        changed[y:y + rh, x:x + rw] = donor[y:y + rh, x:x + rw]
        pasted = candidate
    if not .10 <= pasted.mean() <= .20:
        raise RuntimeError("N3 pasted area outside preregistered range")
    for _ in range(100):
        side = np.sqrt(rng.uniform(.07, .12))
        rh, rw = int(side * h), int(side * w)
        y, x = int(rng.integers(0, h - rh + 1)), int(rng.integers(0, w - rw + 1))
        j = rng.uniform(.08, .22, 8)
        polygon = np.array([
            [x, y + j[0] * rh], [x + j[1] * rw, y], [x + (1 - j[2]) * rw, y],
            [x + rw, y + j[3] * rh], [x + rw, y + (1 - j[4]) * rh],
            [x + (1 - j[5]) * rw, y + rh], [x + j[6] * rw, y + rh],
            [x, y + (1 - j[7]) * rh]], np.int32)
        shadow = np.zeros((h, w), np.uint8)
        cv2.fillPoly(shadow, [polygon], 1)
        if .05 <= shadow.mean() <= .10:
            break
    else:
        raise RuntimeError("N3 shadow area outside preregistered range")
    changed[shadow > 0] = (changed[shadow > 0].astype(np.float32) * .5).astype(np.uint8)
    meta.update({"paste_fraction": float(pasted.mean()), "shadow_fraction": float(shadow.mean()),
                 "shadow_polygon": polygon.tolist(), "shadow_brightness": .5})
    return changed, meta


def to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255


def t_for(name, condition, params_root=None):
    if params_root is not None:
        path = params_root / condition / f"{Path(name).stem}.json"
        meta = json.loads(path.read_text())
        if meta["condition"] != condition or meta["name"] != name or meta["kind"] != "translation":
            raise ValueError(f"invalid V3 parameter file: {path}")
        return np.array([meta["dx"], meta["dy"]], np.float32), "V3_saved"
    angle = image_parameters(name)[0]
    pixels = float(condition[1:])
    return np.array([pixels * np.cos(angle), pixels * np.sin(angle)], np.float32), "V3_generator_seed_2026_name"


def recovery(a, b, label, original, name, params_root):
    rows = {}
    for condition in CONDITIONS:
        t, source = t_for(name, condition, params_root)
        matrix = np.float32([[1, 0, t[0]], [0, 1, t[1]]])
        b_prime = cv2.warpAffine(b, matrix, (b.shape[1], b.shape[0]), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        shifted = estimate_shift(a, b_prime, label)
        row = {"known_t": t.tolist(), "parameter_source": source, "shift": shifted, "error_px": {}}
        for method in METHODS:
            start, end = original[method], shifted[method]
            row["error_px"][method] = (float(np.linalg.norm(np.asarray(end) - start - t))
                                       if start is not None and end is not None else None)
        rows[condition] = row
    return rows


def local_field(a, b, label, global_shift, roof=None):
    h, w = a.shape
    if h % 128 or w % 128:
        raise ValueError("E3 requires an exact 128-pixel grid")
    changed = cv2.dilate(label.astype(np.uint8), np.ones((31, 31), np.uint8))
    sobel_x = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)
    windows = [(y, x) for y in range(0, h, 128) for x in range(0, w, 128)]
    means = np.asarray([gradient[y:y + 128, x:x + 128].mean() for y, x in windows])
    threshold = float(np.quantile(means, .25))
    rows = []
    for (y, x), mean in zip(windows, means):
        if mean < threshold or changed[y:y + 128, x:x + 128].any():
            continue
        aa, bb = a[y:y + 128, x:x + 128], b[y:y + 128, x:x + 128]
        shift, response = cv2.phaseCorrelate(aa.astype(np.float64), bb.astype(np.float64),
                                              cv2.createHanningWindow((128, 128), cv2.CV_64F))
        if response < .1:
            continue
        row = {"y": y, "x": x, "shift": list(map(float, shift)), "response": float(response)}
        if roof is not None:
            fraction = float(roof[y:y + 128, x:x + 128].mean())
            row["roof_fraction"] = fraction
            row["surface"] = "roof" if fraction > .5 else "ground" if fraction < .1 else "mixed"
        rows.append(row)
    C = (float(np.mean([np.linalg.norm(np.asarray(r["shift"]) - global_shift) <= 1.5 for r in rows]))
         if len(rows) >= 8 and global_shift is not None else None)
    return {"valid_windows": len(rows), "C": C, "texture_threshold": threshold, "windows": rows}


def percentiles(values):
    values = np.asarray([v for v in values if v is not None], float)
    return {"n": int(len(values)), "median": float(np.median(values)) if len(values) else None,
            "p90": float(np.quantile(values, .9)) if len(values) else None}


def e1_decision(summary):
    def okay(code, method):
        x = summary[code][method]
        return x["n"] > 0 and x["median"] <= .5 and x["p90"] <= 1
    if all(okay(code, method) for code in ("N1", "N2", "N3") for method in METHODS):
        return "pass"
    if all(okay(code, method) for code in ("N1", "N2") for method in METHODS) and any(
            summary["N3"][method]["median"] > 1 for method in METHODS):
        return "partial_failure_scene_bias"
    return "failure_zero_bias"


def e2_decision(summary):
    return "pass" if all(summary[c][m]["n"] and summary[c][m]["median"] <= .5 and
                         summary[c][m]["p90"] <= 1 for c in CONDITIONS for m in METHODS) else "failure"


def e3_decision(median):
    if median is None:
        return "insufficient_valid_images"
    return "global_translation" if median >= .6 else "local_or_parallax" if median < .4 else "mixed"


def summarize(name, e1, e2, e3):
    e1_summary = {code: {m: percentiles([r["magnitude"][m] for r in e1 if r["condition"] == code])
                         for m in METHODS} for code in ("N0", "N1", "N2", "N3")}
    if any(e1_summary["N0"][m]["median"] != 0 or e1_summary["N0"][m]["p90"] != 0 for m in METHODS):
        raise RuntimeError("N0 is not exactly zero; stop before E1 decision")
    e2_summary = {c: {m: percentiles([r["conditions"][c]["error_px"][m] for r in e2])
                      for m in METHODS} for c in CONDITIONS} if e2 else None
    C = percentiles([r["local"]["C"] for r in e3])
    surfaces = {surface: percentiles([float(np.linalg.norm(w["shift"])) for r in e3
                                      for w in r["local"]["windows"] if w.get("surface") == surface])
                for surface in ("roof", "ground")}
    return {"dataset": name, "e1": {"summary": e1_summary, "decision": e1_decision(e1_summary)},
            "e2": {"summary": e2_summary, "decision": e2_decision(e2_summary) if e2_summary else "descriptive_only"},
            "e3": {"C": C, "decision": e3_decision(C["median"]), "surfaces": surfaces}}


def analyze_pair(name, a_rgb, b_rgb, label, donor, params_root, roof=None, do_e2=True):
    a, b = to_gray(a_rgb), to_gray(b_rgb)
    original = estimate_shift(a, b, label)
    e1 = []
    for code, reference in (("N0", b_rgb), ("N1", b_rgb), ("N2", a_rgb), ("N3", b_rgb)):
        base = b if code != "N2" else a
        if code == "N0":
            changed, meta = base.copy(), {}
        elif code == "N3":
            generated, meta = scene(reference, donor, rng_for(name, code))
            changed = to_gray(generated)
        else:
            generated, meta = photo(reference, rng_for(name, code))
            changed = to_gray(generated)
        shift = estimate_shift(base, changed, label)
        e1.append({"name": name, "condition": code, "shift": shift,
                   "magnitude": {m: float(np.linalg.norm(shift[m])) if shift[m] is not None else None for m in METHODS},
                   "params": meta})
    e2 = {"name": name, "original_shift": original,
          "conditions": recovery(a, b, label, original, name, params_root)} if do_e2 else None
    e3 = {"name": name, "global_shift": original,
          "local": local_field(a, b, label, original["ecc"], roof)}
    return original, e1, e2, e3


@contextmanager
def whu_source(path):
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(prefix="nndl_e1e4_whu_") as temp:
        items = members(archive)
        for split in ("train", "test"):
            for year in ("2012", "2016"):
                matches = [i for i in archive.infolist() if i.filename.endswith(
                    f"/{year}/whole_image/{split}/label/{year}_{split}.tif")]
                if len(matches) != 1:
                    raise ValueError("WHU period building mask missing or ambiguous")
                items[(split, f"roof_{year}")] = matches[0]
        arrays = {}
        for key, item in items.items():
            target = Path(temp) / f"{key[0]}_{key[1]}.tif"
            with archive.open(item) as source, target.open("wb") as output:
                import shutil
                shutil.copyfileobj(source, output)
            arrays[key] = open_tiff(target)
        yield arrays


def whu_pair(arrays, row):
    split, y, x = row["split"], row["y"], row["x"]
    tiles = [np.asarray(arrays[(split, kind)][y:y + 1024, x:x + 1024]) for kind in ("A", "B", "label")]
    a, b, label = tiles
    roof = np.logical_or(*[np.asarray(arrays[(split, f"roof_{year}")][y:y + 1024, x:x + 1024]) > 0
                           for year in ("2012", "2016")])
    return a[:, :, :3].copy(), b[:, :, :3].copy(), label > 0, roof


def overlay(a, b):
    edges = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 75, 150) > 0
    result = b.copy()
    result[edges] = [255, 32, 32]
    return result


def e4_sheet(sample_id, a, b, shift, rng, sheet_dir):
    h, w = b.shape[:2]
    corrected = cv2.warpAffine(b, np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]]), (w, h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    original, fixed = overlay(a, b), overlay(a, corrected)
    side = "left" if rng.integers(2) == 0 else "right"
    left, right = (fixed, original) if side == "left" else (original, fixed)
    canvas = np.concatenate([left, right], axis=1)
    Image.fromarray(canvas).save(sheet_dir / f"{sample_id}.png")
    return {"sample_id": sample_id, "corrected_side": side}


def make_e4(output, source_rows, loaders, sealed):
    sheet_dir = output / "e4_sheets"
    sheet_dir.mkdir()
    rng = np.random.default_rng(SEED)
    key, ratings = [], []
    selected = []
    for dataset in ("levir", "whu"):
        rows = [r for r in source_rows[dataset] if r["shift"]["ecc"] is not None]
        if len(rows) < 40:
            raise ValueError(f"E4 {dataset}: fewer than 40 ECC shifts")
        sorted_rows = sorted(rows, key=lambda r: np.linalg.norm(r["shift"]["ecc"]))
        for group, chosen in (("low", sorted_rows[:20]), ("high", sorted_rows[-20:])):
            selected.extend((dataset, group, row) for row in chosen)
    for index in rng.permutation(len(selected)):
        dataset, group, row = selected[int(index)]
        sample_id = f"sample_{len(ratings):03d}"
        a, b = loaders[dataset](row)
        entry = e4_sheet(sample_id, a, b, row["shift"]["ecc"], rng, sheet_dir)
        key.append({**entry, "dataset": dataset, "group": group, "source": row["name"]})
        ratings.append({"sample_id": sample_id, "choice": ""})
    # Never print or re-open the sealed key before two independent ratings arrive.
    if sealed.exists():
        raise FileExistsError(sealed)
    sealed.write_text(json.dumps(key, indent=2) + "\n")
    with (output / "e4_ratings_template.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sample_id", "choice"))
        writer.writeheader()
        writer.writerows(ratings)
    return len(ratings)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--levir", type=Path, required=True)
    p.add_argument("--whu-zip", type=Path, required=True)
    p.add_argument("--v9-tiles", type=Path, required=True)
    p.add_argument("--s2-test", type=Path, required=True)
    p.add_argument("--params", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    names = sorted(x.name for x in (args.levir / "A").glob("*.png"))
    if len(names) != 128 or any(len(list((args.params / c).glob("*.json"))) != 128 for c in CONDITIONS):
        raise ValueError("LEVIR test or V3 translation parameters incomplete")
    whu_rows = json.loads(args.v9_tiles.read_text())
    if len(whu_rows) != 200:
        raise ValueError("V9 200-tile sample missing")
    s2_names = sorted(x.name for x in (args.s2_test / "Image1").glob("*.png"))
    if len(s2_names) != 1000:
        raise ValueError("S2Looking test sample incomplete")
    s2_names = sorted(np.random.default_rng(SEED).choice(s2_names, size=200, replace=False).tolist())
    args.output.mkdir(parents=True)
    e1, e2, e3, sources = {}, {}, {}, {}
    levir_cache = {}
    def levir_load(name):
        if name not in levir_cache:
            with Image.open(args.levir / "A" / name) as im:
                a = np.asarray(im.convert("RGB"))
            with Image.open(args.levir / "B" / name) as im:
                b = np.asarray(im.convert("RGB"))
            levir_cache[name] = (a, b)
        return levir_cache[name]
    with whu_source(args.whu_zip) as arrays:
        sources["levir"], sources["whu"] = [], []
        for dataset, ids in (("levir", names), ("whu", whu_rows), ("s2looking", s2_names)):
            e1[dataset], e2[dataset], e3[dataset] = [], [], []
            for index, item in enumerate(ids):
                if dataset == "levir":
                    name = item
                    a, b = levir_load(name)
                    label = binary_label(args.levir / "label" / name)
                    donor_index = (index + 1 + int(rng_for(name, "donor").integers(len(names) - 1))) % len(names)
                    donor_name = names[donor_index]
                    donor = levir_load(donor_name)[1]
                    roof, params = None, args.params
                elif dataset == "whu":
                    name = f"{item['split']}_{item['y']}_{item['x']}.png"
                    a, b, label, roof = whu_pair(arrays, item)
                    donor_index = (index + 1 + int(rng_for(name, "donor").integers(len(whu_rows) - 1))) % len(whu_rows)
                    donor_name = str(whu_rows[donor_index])
                    donor = whu_pair(arrays, whu_rows[donor_index])[1]
                    params = None
                else:
                    name = item
                    with Image.open(args.s2_test / "Image1" / name) as im:
                        a = np.asarray(im.convert("RGB"))
                    with Image.open(args.s2_test / "Image2" / name) as im:
                        b = np.asarray(im.convert("RGB"))
                    with Image.open(args.s2_test / "label" / name) as im:
                        label = np.any(np.asarray(im.convert("RGB")) != 0, axis=2)
                    donor_index = (index + 1 + int(rng_for(name, "donor").integers(len(ids) - 1))) % len(ids)
                    donor_name = s2_names[donor_index]
                    with Image.open(args.s2_test / "Image2" / donor_name) as im:
                        donor = np.asarray(im.convert("RGB"))
                    roof, params = None, None
                if a.shape != b.shape or a.shape[:2] != label.shape or a.shape[:2] != donor.shape[:2]:
                    raise ValueError(f"image shape mismatch: {dataset}/{name}")
                shift, null, recovered, local = analyze_pair(name, a, b, label, donor, params, roof,
                                                               do_e2=dataset != "s2looking")
                for row in null:
                    if row["condition"] == "N3":
                        row["params"]["donor"] = donor_name
                e1[dataset].extend(null)
                if recovered is not None:
                    e2[dataset].append(recovered)
                e3[dataset].append(local)
                if dataset in sources:
                    sources[dataset].append({"name": name, "shift": shift, "item": item})
                if (index + 1) % 10 == 0:
                    print(f"{dataset} {index + 1}/{len(ids)}", flush=True)
        loaders = {"levir": lambda row: levir_load(row["name"]),
                   "whu": lambda row: whu_pair(arrays, row["item"])[:2]}
        sealed = Path(__file__).resolve().parents[1] / "docs" / "e4_key_sealed.json"
        sheet_count = make_e4(args.output, sources, loaders, sealed)
    summary = {d: summarize(d, e1[d], e2[d], e3[d]) for d in e1}
    for name, values in (("e1_null.json", e1), ("e2_recovery.json", e2),
                         ("e3_local_field.json", e3), ("e1_e3_summary.json", summary)):
        (args.output / name).write_text(json.dumps(values, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4))
    for dataset, rows in e3.items():
        values = [r["local"]["C"] for r in rows if r["local"]["C"] is not None]
        ax.hist(values, bins=np.linspace(0, 1, 21), alpha=.45, label=dataset)
    ax.set(xlabel="Local consistency C", ylabel="Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "e3_C_histogram.png", dpi=180)
    print(json.dumps({"summary": summary, "e4_sheets": sheet_count}, indent=2), flush=True)


if __name__ == "__main__":
    main()
