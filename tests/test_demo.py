"""Demo: fixed image selection, shift polarity, cache == live (skipped when local data/weights are absent)."""
import sys
import unittest
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import core  # noqa: E402


class SelectionAndGeometry(unittest.TestCase):
    def test_selection_rule_is_fixed_and_outcome_independent(self):
        names = [f"test_{i}.png" for i in range(128)]
        pixels = {n: (9000 if i % 3 else 10) for i, n in enumerate(names)}
        a, b = core.select_images(names, pixels), core.select_images(names, dict(pixels))
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 8)
        self.assertTrue(all(pixels[n] >= core.MIN_LABEL_PIXELS for n in a))

    def test_shift_moves_content_right_and_down_and_reports_valid_area(self):
        img = np.zeros((1024, 1024, 3), np.uint8)
        img[100, 200] = 255
        out, valid = core.shift(img, 5, 7)
        ys, xs = np.nonzero(out[..., 0])
        self.assertEqual((ys[0], xs[0]), (107, 205))
        self.assertFalse(valid[0, 0])
        self.assertTrue(valid[7, 5])
        self.assertEqual(int(valid.sum()), (1024 - 5) * (1024 - 7))

    def test_f1_and_overlay_colours(self):
        label = np.zeros((1024, 1024), bool)
        label[:100, :100] = True
        pred = np.zeros_like(label)
        pred[:50, :100] = True
        pred[500:520, 500:520] = True
        valid = np.ones_like(label)
        f1, tp, fp, fn = core.f1_and_counts(pred, label, valid)
        self.assertEqual((tp, fp, fn), (5000, 400, 5000))
        self.assertAlmostEqual(f1, 2 * 5000 / (2 * 5000 + 400 + 5000))
        img = core.overlay(np.full((1024, 1024, 3), 100, np.uint8), pred, label, valid, size=1024)
        self.assertGreater(img[10, 10, 1], img[10, 10, 0])          # TP greenish
        self.assertGreater(img[510, 510, 0], img[510, 510, 1])      # FP reddish
        self.assertGreater(img[80, 50, 2], img[80, 50, 0])          # FN bluish


@unittest.skipUnless((core.DATA / "A").exists() and (ROOT / "results/v5_download/best_ckpt.pt").exists(),
                     "local data/weights not present")
class CacheEqualsLive(unittest.TestCase):
    def test_cached_response_matches_live(self):
        name = core.list_images()[0]
        with tempfile.TemporaryDirectory() as tmp:
            core.CACHE = Path(tmp)
            try:
                for perturbed in ("A", "B"):
                    for direction in ("right", "up"):
                        dx, dy = (np.array(core.DIRECTIONS[direction]) * 8).tolist()
                        _, _, pred, valid, _, _ = core.variant("bit_seed0", name, perturbed, dx, dy, "none", False)
                        path = core.cache_path("bit_seed0", name, perturbed, "none", dx, dy)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        from PIL import Image
                        Image.fromarray(pred.astype(np.uint8) | (valid.astype(np.uint8) << 1)).save(path)
                for perturbed in ("A", "B"):
                    _, _, pred, valid, _, _ = core.variant("bit_seed0", name, perturbed, 0, 0, "none", False)
                    from PIL import Image
                    p = core.cache_path("bit_seed0", name, perturbed, "none", 0, 0)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(pred.astype(np.uint8) | (valid.astype(np.uint8) << 1)).save(p)
                base = {"image": name, "model": "bit_seed0", "direction": "right", "magnitude": 8,
                        "perturbed": "B", "reference": "A", "registration": "none"}
                live, cached = core.respond({**base, "mode": "live"}), core.respond({**base, "mode": "cache"})
                self.assertEqual(live["f1"], cached["f1"])
                self.assertEqual(live["overlay"], cached["overlay"])
                self.assertEqual(cached["inference_seconds"], 0.0)
            finally:
                core.CACHE = Path(core.__file__).resolve().parent / "cache"

    def test_prebuilt_cache_matches_live_for_every_model(self):
        """Uses the real demo/cache (skipped if it has not been built): live and cached responses must agree exactly."""
        real = Path(core.__file__).resolve().parent / "cache"
        if not real.exists():
            self.skipTest("demo/cache not built")
        name = core.list_images()[0]
        cases = [dict(direction="right", magnitude=16, perturbed="B", reference="A", registration="none"),
                 dict(direction="left", magnitude=8, perturbed="A", reference="B", registration="none"),
                 dict(direction="up", magnitude=24, perturbed="A", reference="A", registration="ecc")]
        checked = 0
        for entry in core.MODELS.config:
            if not entry["available"] or not (real / entry["id"]).exists():
                continue
            for case in cases:
                base = {"image": name, "model": entry["id"], **case}
                live, cached = core.respond({**base, "mode": "live"}), core.respond({**base, "mode": "cache"})
                self.assertEqual(live["f1"], cached["f1"], (entry["id"], case))
                self.assertEqual(live["overlay"], cached["overlay"], (entry["id"], case))
                self.assertEqual(live["selected"], cached["selected"])
                checked += 1
        self.assertGreaterEqual(checked, 3)
        print("cache/live agreement checked on", checked, "model x query combinations")

    def test_zero_shift_clean_scores_are_equal_for_all_protocols(self):
        name = core.list_images()[0]
        r = core.respond({"image": name, "model": "bit_seed0", "direction": "right", "magnitude": 0,
                          "perturbed": "B", "reference": "A", "registration": "none", "mode": "live"})
        self.assertEqual(r["f1"]["P1"], r["f1"]["P2"])
        self.assertEqual(r["f1"]["P1"], r["f1"]["P3"])


if __name__ == "__main__":
    unittest.main()
