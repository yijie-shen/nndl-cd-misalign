"""Demo core: model loading, translation perturbation, optional ECC registration, scoring, rendering, cache.

DEMO ONLY: nothing computed here goes into the report (MPS/CPU numerics differ from the cloud GPU runs).
Perturbations here are plain integer translations (zero fill), not the preregistered S-stack parameters.
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party" / "BIT_CD"))
DATA = Path(os.environ.get("DEMO_DATA", ROOT / "data" / "levir_prepared" / "levir_1024" / "test"))
CACHE = Path(os.environ.get("DEMO_CACHE", Path(__file__).resolve().parent / "cache"))
DISCLAIMER = "Demo only - numbers are NOT report results (演示用，不进报告)"
DIRECTIONS = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
CACHE_MAGNITUDES = (0, 4, 8, 12, 16, 20, 24)
MIN_LABEL_PIXELS = 5000


def select_images(names, label_pixels, count=8, seed=2026):
    """Fixed selection rule, written before any prediction was looked at: numpy default_rng(2026) draws `count`
    of the test originals with >= 5000 changed label pixels. Never chosen by model output."""
    eligible = [n for n in names if label_pixels[n] >= MIN_LABEL_PIXELS]
    rng = np.random.default_rng(seed)
    return [eligible[i] for i in sorted(rng.choice(len(eligible), size=count, replace=False))]


def list_images():
    names = sorted(p.name for p in (DATA / "A").glob("*.png"))
    pixels = {n: int((np.asarray(Image.open(DATA / "label" / n)) == 255).sum()) for n in names}
    return select_images(names, pixels)


def load_rgb(name, which):
    return np.asarray(Image.open(DATA / which / name).convert("RGB")).copy()


def load_label(name):
    return np.asarray(Image.open(DATA / "label" / name).convert("L")) == 255


def shift(image, dx, dy):
    """Content moves right/down for positive dx/dy; zero fill. Returns (shifted, valid mask)."""
    h, w = image.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST) > 0
    return out, valid


# --------------------------------------------------------------------------------------- models
class Models:
    def __init__(self):
        self.config = json.loads((Path(__file__).with_name("models.json")).read_text())
        for m in self.config:
            m["resolved"] = self.resolve(m)
            m["available"] = m["resolved"] is not None
        self.nets = {}
        self.lock = threading.Lock()
        self.device = None

    @staticmethod
    def resolve(entry):
        """Weight file for a registry entry: repo-relative `checkpoint`, project-relative `paths`, or the release file
        in $DEMO_WEIGHTS_DIR (weights are not in git: download them from the GitHub release)."""
        candidates = []
        if entry.get("checkpoint"):
            candidates.append(ROOT / entry["checkpoint"])
        candidates += [ROOT.parent / p for p in entry.get("paths", [])]
        if entry.get("release_file") and os.environ.get("DEMO_WEIGHTS_DIR"):
            candidates.append(Path(os.environ["DEMO_WEIGHTS_DIR"]) / entry["release_file"])
        return next((p for p in candidates if p.exists()), None)

    @staticmethod
    def verify(entry, path):
        import hashlib
        digest = hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()
        if entry.get("sha256") and digest != entry["sha256"]:
            raise ValueError(f"SHA256 mismatch for {path}: {digest}")

    def get(self, model_id):
        with self.lock:
            if model_id in self.nets:
                return self.nets[model_id]
            import torch
            from models.networks import define_G
            entry = next(m for m in self.config if m["id"] == model_id)
            if not entry["available"]:
                raise ValueError(f"model '{model_id}' is not available locally yet")
            if self.device is None:
                want = os.environ.get("DEMO_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
                self.device = torch.device(want)
            net = define_G(argparse.Namespace(net_G=entry["net"], pretrained_backbone=False), gpu_ids=[])
            self.verify(entry, entry["resolved"])
            with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
                checkpoint = torch.load(entry["resolved"], map_location="cpu", weights_only=True)
            net.load_state_dict(checkpoint["model_G_state_dict"])
            self.nets[model_id] = net.to(self.device).eval()
            return self.nets[model_id]

    def predict(self, model_id, a, b):
        """1024x1024 uint8 RGB pair -> bool change mask, via the 16 tiles of 256 px (batched)."""
        import torch
        net = self.get(model_id)
        tiles = lambda img: [img[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] for r in range(4) for c in range(4)]
        to_t = lambda ts: torch.from_numpy(np.stack(ts)).permute(0, 3, 1, 2).float().div(255).sub(.5).div(.5)
        with torch.inference_mode():
            out = net(to_t(tiles(a)).to(self.device), to_t(tiles(b)).to(self.device)).argmax(1).cpu().numpy().astype(bool)
        canvas = np.zeros((1024, 1024), bool)
        for k in range(16):
            r, c = divmod(k, 4)
            canvas[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] = out[k]
        return canvas


MODELS = Models()


# --------------------------------------------------------------------------------------- variants
def build_pair(name, perturbed, dx, dy, registration):
    """Observed pair for one perturbation. Returns (a_obs, b_obs, a_used, b_used, valid, note)."""
    a, b = load_rgb(name, "A"), load_rgb(name, "B")
    if perturbed == "B":
        b_obs, valid = shift(b, dx, dy)
        return a, b_obs, a, b_obs, valid, ""
    a_obs, valid = shift(a, dx, dy)
    a_used, note = a_obs, ""
    if registration == "ecc" and (dx or dy):
        import register_a_to_b as reg
        valid_u8 = valid.astype(np.uint8) * 255
        try:
            warp, _ = reg.register_ecc(a_obs, valid_u8, b, reg.unchanged_mask(load_label(name).astype(np.uint8) * 255),
                                       cv2.MOTION_TRANSLATION)
        except cv2.error:
            warp = None
        if reg.rejects(warp, a.shape[:2]):
            note, warp = "ECC rejected (>32 px or failed): unregistered A' used", None
        a_used, valid = reg.apply_registration(a_obs, valid_u8, warp, np.full(valid.shape, 255, np.uint8))
        valid = valid > 0
    return a_obs, b, a_used, b, valid, note


def cache_path(model_id, name, perturbed, registration, dx, dy):
    return CACHE / model_id / Path(name).stem / f"{perturbed}_{registration}_{dx}_{dy}.png"


def variant(model_id, name, perturbed, dx, dy, registration, use_cache):
    """Prediction + valid mask (+ observed images) for one perturbation; from cache or live inference."""
    a_obs, b_obs, a_used, b_used, valid, note = build_pair(name, perturbed, dx, dy, registration) if not use_cache \
        else (None, None, None, None, None, "")
    path = cache_path(model_id, name, perturbed, registration, dx, dy)
    if use_cache:
        if not path.exists():
            raise FileNotFoundError(f"not in cache: {path.relative_to(CACHE)}")
        packed = np.asarray(Image.open(path))
        a_obs, b_obs, _, _, _, note = build_pair(name, perturbed, dx, dy, "none")      # inputs are cheap, rebuilt
        return a_obs, b_obs, (packed & 1) > 0, (packed & 2) > 0, note, 0.0
    started = time.perf_counter()
    pred = MODELS.predict(model_id, a_used, b_used)
    return a_obs, b_obs, pred, valid, note, time.perf_counter() - started


def f1_and_counts(pred, label, valid):
    tp = int((pred & label & valid).sum())
    fp = int((pred & ~label & valid).sum())
    fn = int((~pred & label & valid).sum())
    return (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0), tp, fp, fn


def overlay(base, pred, label, valid, size=512):
    tp, fp, fn = pred & label, pred & ~label, ~pred & label
    out = base.astype(np.float32)
    for mask, color in ((tp, (0, 200, 0)), (fp, (230, 30, 30)), (fn, (40, 80, 255))):
        m = (mask & valid)[..., None]
        out = np.where(m, 0.4 * out + 0.6 * np.array(color, np.float32), out)
    out = np.where(valid[..., None], out, out * 0.35)
    return cv2.resize(out.astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)


def jpeg_b64(image, size=512, quality=85):
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA) if image.shape[0] != size else image
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def respond(p):
    """p: image, model, direction, magnitude, perturbed (A|B), reference (A|B), registration, mode (live|cache)."""
    name, use_cache = p["image"], p.get("mode") == "cache"
    dx, dy = (np.array(DIRECTIONS[p["direction"]]) * int(p["magnitude"])).tolist()
    if int(p["magnitude"]) == 0:
        dx = dy = 0
    reg_mode = p.get("registration", "none")
    label = load_label(name)
    # B' (shared by P1 and P3) and A' (P2); registration only applies to the A-perturbed branch
    aB, bB, predB, validB, noteB, tB = variant(p["model"], name, "B", dx, dy, "none", use_cache)
    aA, bA, predA, validA, noteA, tA = variant(p["model"], name, "A", dx, dy, reg_mode, use_cache)
    label_B_frame, _ = shift(label.astype(np.uint8) * 255, dx, dy)          # label following a perturbed B
    label_A_frame = label_B_frame                                              # ...or a perturbed A (same shift)
    f1 = {"P1": f1_and_counts(predB, label, validB), "P2": f1_and_counts(predA, label, validA),
          "P3": f1_and_counts(predB, label_B_frame > 0, validB)}
    perturbed, reference = p["perturbed"], p["reference"]
    if perturbed == "B":
        a_obs, b_obs, pred, valid = aB, bB, predB, validB
        gt, frame = (label, aB) if reference == "A" else (label_B_frame > 0, bB)
    else:
        a_obs, b_obs, pred, valid = aA, bA, predA, validA
        gt, frame = (label, bA) if reference == "B" else (label_A_frame > 0, aA)
    combo = {("B", "A"): "P1", ("A", "B"): "P2", ("B", "B"): "P3", ("A", "A"): "P3 (A-perturbed analogue)"}[(perturbed, reference)]
    selected = f1_and_counts(pred, gt, valid)
    return {"a_obs": jpeg_b64(a_obs), "b_obs": jpeg_b64(b_obs), "overlay": jpeg_b64(overlay(frame, pred, gt, valid)),
            "f1": {k: round(v[0] * 100, 2) for k, v in f1.items()}, "selected": round(selected[0] * 100, 2),
            "selected_protocol": combo, "shift": [dx, dy], "mode": "cache" if use_cache else "live",
            "inference_seconds": round(tA + tB, 3), "note": noteA or noteB, "disclaimer": DISCLAIMER}


# --------------------------------------------------------------------------------------- cache
def build_cache(model_ids, images, registrations=("none", "ecc")):
    """Pre-compute prediction masks (bit0 = change, bit1 = valid) for every UI combination the cache mode serves."""
    for model_id in model_ids:
        for name in images:
            for perturbed in ("A", "B"):
                for reg_mode in (registrations if perturbed == "A" else ("none",)):
                    for direction, (ux, uy) in DIRECTIONS.items():
                        for mag in CACHE_MAGNITUDES:
                            dx, dy = ux * mag, uy * mag
                            if mag == 0 and direction != "right":
                                continue
                            path = cache_path(model_id, name, perturbed, reg_mode, dx, dy)
                            if path.exists():
                                continue
                            _, _, pred, valid, _, _ = variant(model_id, name, perturbed, dx, dy, reg_mode, False)
                            path.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(pred.astype(np.uint8) | (valid.astype(np.uint8) << 1)).save(path, optimize=True)
            print("cached", model_id, name, flush=True)


def cache_size_mb():
    return sum(f.stat().st_size for f in CACHE.rglob("*.png")) / 1e6 if CACHE.exists() else 0.0
