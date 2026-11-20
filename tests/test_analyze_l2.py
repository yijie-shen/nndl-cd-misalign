"""L2: FS from per-image [tn, fp, fn, tp] counts."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import analyze_d as ad  # noqa: E402
import analyze_l2 as l2  # noqa: E402

DRAW = ad.bootstrap_draws()


def counts_with_f1(f, seed, n=128, total=1000):
    rng = np.random.default_rng(seed)
    k = np.round((1 - f) * total * (1 + rng.uniform(-.1, .1, n))).astype(np.int64)
    return np.stack([np.full(n, 50000), k, k, total - k], axis=1)      # [tn, fp, fn, tp]


class L2Tests(unittest.TestCase):
    def test_count_layout(self):
        c = l2.as_confusion(np.array([[1, 2, 3, 4]]))
        self.assertEqual(c[0].tolist(), [[1, 2], [3, 4]])

    def test_fs_known_value(self):
        clean, p1, p2 = (l2.as_confusion(counts_with_f1(f, s)) for f, s in ((.9, 1), (.6, 2), (.88, 3)))
        out = l2.frame_share(clean, p1, p2, DRAW)
        self.assertAlmostEqual(out["FS"]["point"], (0.3 - 0.02) / 0.3, delta=0.02)
        self.assertGreater(out["FS"]["ci95"][0], 0.8)

    def test_zero_p1_loss_is_null(self):
        clean = l2.as_confusion(counts_with_f1(.9, 1))
        out = l2.frame_share(clean, clean.copy(), l2.as_confusion(counts_with_f1(.8, 2)), DRAW)
        self.assertIsNone(out["FS"]["point"])
        self.assertEqual(out["FS"]["flag"], "zero_denominator")

    def test_same_p1_and_p2_gives_zero_fs(self):
        clean = l2.as_confusion(counts_with_f1(.9, 1))
        p = l2.as_confusion(counts_with_f1(.7, 2))
        self.assertAlmostEqual(l2.frame_share(clean, p, p.copy(), DRAW)["FS"]["point"], 0.0, places=12)

    def test_model_table_has_all_cells(self):
        counts = {"clean_0_none": counts_with_f1(.9, 0)}
        for m in l2.MAGNITUDES:
            for d in l2.DIRECTIONS:
                counts[f"P1_{m}_{d}"] = counts_with_f1(.6, 1)
                counts[f"P2_{m}_{d}"] = counts_with_f1(.85, 2)
                counts[f"P3_{m}_{d}"] = counts_with_f1(.85, 3)
        table = l2.model_table(counts, DRAW)
        self.assertEqual(set(table["by_magnitude"]), {"4", "8", "16"})
        self.assertIn("pooled", table["by_magnitude"]["8"])
        self.assertGreater(table["by_magnitude"]["8"]["pooled"]["FS"]["point"], 0.7)


if __name__ == "__main__":
    unittest.main()
