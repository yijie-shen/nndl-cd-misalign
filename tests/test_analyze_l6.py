import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import analyze_l6 as l6  # noqa: E402


class L6Tests(unittest.TestCase):
    def test_detection_rates_and_empty_bins(self):
        counts = {"T8": {"small_detected": 3, "small_total": 4, "medium_detected": 0, "medium_total": 0,
                         "large_detected": 5, "large_total": 5, "new_fp_near_gt": 1}}
        out = l6.detection_rates(counts)["T8"]
        self.assertEqual(out["small_rate"], 0.75)
        self.assertIsNone(out["medium_rate"])
        self.assertEqual(out["large_rate"], 1.0)
        self.assertEqual(out["new_fp_near_gt"], 1)


if __name__ == "__main__":
    unittest.main()
