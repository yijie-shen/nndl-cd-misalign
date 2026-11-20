import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import make_gallery as mg  # noqa: E402


class GalleryTests(unittest.TestCase):
    def test_selection_is_deterministic_and_outcome_independent(self):
        names = [f"test_{i}.png" for i in range(100)]
        pixels = {n: (6000 if i % 2 == 0 else 100) for i, n in enumerate(names)}
        loss_a = {n: float(i) for i, n in enumerate(names)}
        loss_b = {n: float(100 - i) for i, n in enumerate(names)}
        r1, w1 = mg.select(names, pixels, loss_a)
        r2, w2 = mg.select(names, pixels, loss_b)
        self.assertEqual(r1, r2)                       # random part never looks at losses
        self.assertEqual(len(set(r1)), 6)
        self.assertTrue(all(pixels[n] >= mg.MIN_LABEL_PIXELS for n in r1))
        self.assertEqual((w1, w2), ("test_99.png", "test_0.png"))

    def test_overlay_draws_both_colours(self):
        img = np.zeros((64, 64, 3), np.uint8)
        t = np.zeros((64, 64), bool); t[10:30, 10:30] = True
        p = np.zeros((64, 64), bool); p[35:55, 35:55] = True
        out = mg.contour_overlay(img, p, t)
        self.assertTrue((out[..., 1] == 255).any() and (out[..., 0] == 255).any())


if __name__ == "__main__":
    unittest.main()
