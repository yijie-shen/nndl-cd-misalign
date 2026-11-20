"""L3: estimator-audit helpers on synthetic textures."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_estimators as ae  # noqa: E402
from make_perturb import image_parameters, transform  # noqa: E402
from test_f4_register import pair  # noqa: E402


class EstimatorTests(unittest.TestCase):
    def test_estimators_recover_known_translation_with_sign(self):
        a, b, label = pair(11, changed=False)
        for level in ("T4", "T16"):
            pert, valid, meta = transform(a, level, image_parameters("test_11.png"))
            known = np.array([meta["dx"], meta["dy"]])
            for method in ("phase", "ecc", "orb"):
                shift, _ = ae.run_estimator(method, pert, valid, b, label)
                self.assertIsNotNone(shift, (level, method))
                self.assertLess(np.hypot(*(np.array(shift) - known)), 1.0, (level, method, shift, known))

    def test_zero_shift_gives_zero_estimate(self):
        a, b, label = pair(12, changed=False)
        valid = np.full(a.shape[:2], 255, np.uint8)
        for method in ("phase", "ecc"):
            shift, _ = ae.run_estimator(method, a, valid, b, label)
            self.assertLess(np.hypot(*shift), 0.1)

    def test_rejection_and_failure_are_reported_not_raised(self):
        flat = np.full((256, 256, 3), 128, np.uint8)
        valid = np.full((256, 256), 255, np.uint8)
        shift, message = ae.run_estimator("orb", flat, valid, flat, np.zeros((256, 256), np.uint8))
        self.assertIsNone(shift)
        self.assertTrue(message)
        shift, message = ae.run_estimator("phase", flat, valid, flat, np.zeros((256, 256), np.uint8))
        self.assertIsNone(shift)

    def test_summary_counts_rejections_as_failures(self):
        rows = [{"method": "ecc", "level": "T4", "accepted": True, "err_known_px": 0.5,
                 "err_known_plus_native_px": 0.4, "seconds_cpu": 1.0},
                {"method": "ecc", "level": "T4", "accepted": True, "err_known_px": 3.0,
                 "err_known_plus_native_px": None, "seconds_cpu": 2.0},
                {"method": "ecc", "level": "T4", "accepted": False, "err_known_px": None,
                 "err_known_plus_native_px": None, "seconds_cpu": 3.0}]
        s = ae.summarize(rows)["ecc"]["T4"]
        self.assertEqual((s["rows"], s["accepted"]), (3, 2))
        self.assertAlmostEqual(s["fraction_err_over_2px_of_all"], 2 / 3)
        self.assertAlmostEqual(s["err_known_median"], 1.75)
        self.assertEqual(s["cpu_seconds_median"], 2.0)


if __name__ == "__main__":
    unittest.main()
