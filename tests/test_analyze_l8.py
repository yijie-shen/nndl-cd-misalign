"""L8: direction-asymmetry correlation on constructed data."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import analyze_l8 as l8  # noqa: E402


def build(sign, n=60, seed=0, magnitude=16):
    """Losses grow with the projection of the native offset on the shift direction (sign=+1) or shrink (-1)."""
    rng = np.random.default_rng(seed)
    names = [f"test_{i}.png" for i in range(n)]
    v7 = {name: tuple(rng.normal(0, 3, 2)) for name in names}        # V7 = B relative to A; d = -V7
    counts = {"clean_0_none": np.tile([[1000, 20, 20, 400]], (n, 1))}
    for k, u in l8.UNIT.items():
        proj = np.array([-(v7[nm][0] * u[0] + v7[nm][1] * u[1]) for nm in names])
        fp = np.clip(100 + sign * 12 * proj + rng.normal(0, 3, n), 0, None).astype(int)
        counts[f"P2_{magnitude}_{k}"] = np.stack([np.full(n, 1000), fp, fp, 400 - 0 * fp], axis=1)
    return names, counts, v7


class L8Tests(unittest.TestCase):
    def test_f1_and_nan(self):
        f = l8.per_image_f1(np.array([[5, 0, 0, 0], [0, 1, 1, 8]]))
        self.assertTrue(np.isnan(f[0]))
        self.assertAlmostEqual(f[1], 16 / 18)

    def test_positive_relation_detected(self):
        names, counts, v7 = build(+1)
        out = l8.analyse(names, counts, v7, 16)
        self.assertGreater(out["spearman"], 0.5)
        self.assertTrue(out["direction_confirmed"])

    def test_negative_relation_not_confirmed(self):
        names, counts, v7 = build(-1)
        out = l8.analyse(names, counts, v7, 16)
        self.assertLess(out["spearman"], -0.5)
        self.assertFalse(out["direction_confirmed"])

    def test_sign_convention_a_relative_to_b_is_minus_v7(self):
        names, counts, v7 = build(+1)
        flipped = {k: (-x, -y) for k, (x, y) in v7.items()}      # wrong sign flips the correlation
        self.assertLess(l8.analyse(names, counts, flipped, 16)["spearman"], 0)

    def test_images_without_native_or_clean_positives_are_dropped(self):
        names, counts, v7 = build(+1, n=20)
        counts["clean_0_none"][3] = [1000, 0, 0, 0]
        v7.pop(names[5])
        self.assertEqual(l8.analyse(names, counts, v7, 16)["images"], 18)

    def test_reliable_subset(self):
        names, counts, v7 = build(+1, n=20)
        self.assertEqual(l8.analyse(names, counts, v7, 16, reliable=set(names[:10]))["images"], 10)


if __name__ == "__main__":
    unittest.main()
