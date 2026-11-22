"""Exploratory label-free ECC option: default behaviour unchanged, label-free mask uses no label."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref_stack" / "scripts"))
from make_perturb import image_parameters, transform  # noqa: E402
import register_a_to_b as reg  # noqa: E402
from tests.test_f4_register import pair  # noqa: E402


class LabelFreeMask(unittest.TestCase):
    def test_default_mask_is_unchanged(self):
        label = np.zeros((64, 64), np.uint8)
        label[20:30, 20:30] = 255
        mask = reg.unchanged_mask(label)
        self.assertEqual(mask[25, 25], 0)
        self.assertEqual(mask[0, 0], 255)
        self.assertTrue(np.array_equal(mask, reg.unchanged_mask(label, label_free=False)))

    def test_label_free_mask_ignores_the_label(self):
        label = np.zeros((64, 64), np.uint8)
        label[20:30, 20:30] = 255
        mask = reg.unchanged_mask(label, label_free=True)
        self.assertTrue((mask == 255).all())
        self.assertEqual(mask.shape, (64, 64))
        self.assertTrue(np.array_equal(mask, reg.unchanged_mask(np.zeros_like(label))))

    def test_run_method_flag(self):
        a, b, label = pair(5)
        a_pert, a_valid, meta = transform(a, "T4", image_parameters("t.png"))
        w_default, _, _ = reg.run_method("ecc", "T4", a_pert, a_valid, b, label, meta)
        w_free, _, _ = reg.run_method("ecc", "T4", a_pert, a_valid, b, label, meta, label_free=True)
        w_zero, _, _ = reg.run_method("ecc", "T4", a_pert, a_valid, b, np.zeros_like(label), meta)
        self.assertTrue(np.array_equal(w_free, w_zero))           # label-free == label of all zeros
        self.assertIsNotNone(w_default)
        self.assertLess(np.abs(w_free[:, 2] - w_default[:, 2]).max(), 1.0)  # both recover the 4 px shift

    def test_label_free_result_independent_of_label(self):
        a, b, label = pair(6)
        a_pert, a_valid, meta = transform(a, "T4", image_parameters("t.png"))
        w1, _, _ = reg.run_method("ecc", "T4", a_pert, a_valid, b, label, meta, label_free=True)
        w2, _, _ = reg.run_method("ecc", "T4", a_pert, a_valid, b, 255 - label, meta, label_free=True)
        self.assertTrue(np.array_equal(w1, w2))


if __name__ == "__main__":
    unittest.main()
