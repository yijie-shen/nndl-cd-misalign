"""Formal drivers: helpers for D6/D9/L9 etc."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import formal_driver as fd  # noqa: E402


class HelperTests(unittest.TestCase):
    def test_originals_from_tile_names(self):
        out = fd.originals_from_tiles(["test_1_0_0.png", "test_1_3_3.png", "test_102_2_1.png"])
        self.assertEqual(out.tolist(), ["test_1.png", "test_1.png", "test_102.png"])

    def test_per_original_cm_regroups_tiles_and_checks_counts(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            names = np.array([f"test_{o}_{r}_{c}.png" for o in range(128) for r in range(4) for c in range(4)])
            cm = np.ones((2048, 2, 2), np.int64)
            np.savez(Path(tmp) / "a.npz", names=names, originals=np.array([n[:-4] for n in names]), cm=cm)
            unique, grouped = fd.per_original_cm(Path(tmp) / "a.npz", regroup=True)
            self.assertEqual(len(unique), 128)
            self.assertEqual(grouped.shape, (128, 2, 2))
            self.assertTrue((grouped == 16).all())
            with self.assertRaises(ValueError):
                fd.per_original_cm(Path(tmp) / "a.npz", regroup=False)       # 2048 clusters, not 128


if __name__ == "__main__":
    unittest.main()
