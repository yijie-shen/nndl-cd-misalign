import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tools.estimator_checks import analyze_pair, make_e4, recovery, scene
from tools.label_frame import estimate_shift


class EstimatorChecksTests(unittest.TestCase):
    def test_n0_is_exact_zero(self):
        rng = np.random.default_rng(2026)
        rgb = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        _, rows, _, _ = analyze_pair("same.png", rgb, rgb.copy(), np.zeros((128, 128), bool),
                                     rgb, None, do_e2=False)
        n0 = rows[0]
        self.assertEqual(n0["condition"], "N0")
        self.assertEqual(n0["magnitude"], {"ecc": 0.0, "phase": 0.0})

    def test_e2_recovers_known_translation(self):
        rng = np.random.default_rng(3)
        image = cv2.GaussianBlur(rng.random((512, 512), dtype=np.float32), (0, 0), 1)
        label = np.zeros((512, 512), bool)
        original = estimate_shift(image, image.copy(), label)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for condition in ("T2", "T4", "T8"):
                folder = root / condition
                folder.mkdir()
                (folder / "synthetic.json").write_text(json.dumps({
                    "name": "synthetic.png", "condition": condition, "kind": "translation",
                    "dx": float(condition[1:]), "dy": 0}))
            results = recovery(image, image, label, original, "synthetic.png", root)
            for condition in ("T2", "T4", "T8"):
                for method in ("ecc", "phase"):
                    self.assertIsNotNone(results[condition]["error_px"][method])
                    self.assertLessEqual(results[condition]["error_px"][method], .5)

    def test_n3_area_and_e4_key_separation(self):
        rng = np.random.default_rng(1)
        rgb = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        donor = 255 - rgb
        _, params = scene(rgb, donor, np.random.default_rng(2026))
        self.assertGreaterEqual(params["paste_fraction"], .1)
        self.assertLessEqual(params["paste_fraction"], .2)
        self.assertGreaterEqual(params["shadow_fraction"], .05)
        self.assertLessEqual(params["shadow_fraction"], .1)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            output.mkdir()
            key = Path(tmp) / "docs" / "e4_key_sealed.json"
            key.parent.mkdir()
            rows = {d: [{"name": f"{d}_{i}", "shift": {"ecc": [float(i), 0]}}
                        for i in range(40)] for d in ("levir", "whu")}
            loaders = {d: lambda row: (rgb, donor) for d in rows}
            self.assertEqual(make_e4(output, rows, loaders, key), 80)
            self.assertTrue(key.exists())
            self.assertFalse((output / "e4_sheets" / key.name).exists())
            self.assertEqual(len(list((output / "e4_sheets").glob("sample_*.png"))), 80)
            self.assertFalse(any("high" in p.name or "low" in p.name
                                 for p in (output / "e4_sheets").glob("*.png")))
            with (output / "e4_ratings_template.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 80)


if __name__ == "__main__":
    unittest.main()
