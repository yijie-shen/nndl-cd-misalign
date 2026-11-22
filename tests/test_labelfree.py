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


class ReferenceEccSwitch(unittest.TestCase):
    """NNDL_ECC_LABEL_FREE=1 switches reference_ecc to a label-free mask; the default stays label-assisted."""

    @staticmethod
    def load(value):
        import importlib
        import os
        old = os.environ.get("NNDL_ECC_LABEL_FREE")
        try:
            if value is None:
                os.environ.pop("NNDL_ECC_LABEL_FREE", None)
            else:
                os.environ["NNDL_ECC_LABEL_FREE"] = value
            import reference_ecc
            return importlib.reload(reference_ecc)
        finally:
            if old is None:
                os.environ.pop("NNDL_ECC_LABEL_FREE", None)
            else:
                os.environ["NNDL_ECC_LABEL_FREE"] = old

    def test_default_and_switch(self):
        self.assertTrue(self.load(None).USE_LABEL_MASK)
        self.assertTrue(self.load("0").USE_LABEL_MASK)
        self.assertFalse(self.load("1").USE_LABEL_MASK)
        self.load(None)

    def test_label_free_estimate_ignores_the_label(self):
        from tests.test_f4_register import pair
        a, b, label = pair(8)
        a, label = a, label
        module = self.load("1")
        try:
            e1, _ = module._estimate(a, b, label, "B", (0, 0), (0, 0))
            e2, _ = module._estimate(a, b, 255 - label, "B", (0, 0), (0, 0))
            self.assertEqual(e1, e2)
        finally:
            self.load(None)
