"""R2 / addendum 2: chrono_ecc and chrono_ecc_rel in ref_stack, plus regression of the existing methods."""
import sys
import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref_stack" / "scripts"))
sys.path.insert(0, str(ROOT / "third_party" / "BIT_CD"))
import reference_ecc as recc  # noqa: E402
import reference_geometry as rg  # noqa: E402
import reference_study as rs  # noqa: E402
from tests.test_r0_threshold_counts import FakeModel, cpu_as_cuda, load_original, make_frames  # noqa: E402
from tests.test_f4_register import pair  # noqa: E402


class FakeFrames:
    def __init__(self, array):
        self.array = array
        self.names = [f"t{i}.png" for i in range(len(array))]


def textured_frames(native=(3, 2), seeds=(31,)):
    """A = texture; B = A displaced by the native offset (A relative to B = -native); label with a changed block."""
    out = []
    for seed in seeds:
        a, _, _ = pair(seed, changed=False)
        b = rg.pull(a, 0, 0, 1024, 1024, native[0], native[1], 128)
        label = np.zeros((1024, 1024), np.uint8)
        label[400:560, 300:520] = 1
        out.append(np.concatenate([a, b, label[..., None]], axis=2))
    return FakeFrames(np.stack(out))


class EccEstimatorTests(unittest.TestCase):
    def test_chrono_ecc_corrects_native_plus_synthetic_and_rel_only_synthetic(self):
        frames = textured_frames(native=(3, 2))
        cond = rs.condition("B", v=(8, -4))
        full = recc.ecc_estimate_frame(frames.array[0], cond)
        rel = recc.ecc_estimate_frame(frames.array[0], cond, relative=True)
        self.assertTrue(full["accepted"] and rel["accepted"])
        self.assertEqual(full["correction"], [8 - 3, -4 - 2])      # source relative to reference = v + (A rel. B)
        self.assertEqual(rel["correction"], [8, -4])               # only the synthetic displacement
        self.assertLess(abs(rel["estimate_float"][0] - 8) + abs(rel["estimate_float"][1] + 4), 0.2)

    def test_reference_a_roles_are_swapped_consistently(self):
        frames = textured_frames(native=(3, 2))
        cond = rs.condition("A", v=(8, -4))          # source = B shifted by v, reference = A
        rel = recc.ecc_estimate_frame(frames.array[0], cond, relative=True)
        self.assertEqual(rel["correction"], [8, -4])
        full = recc.ecc_estimate_frame(frames.array[0], cond)
        self.assertEqual(full["correction"], [8 + 3, -4 + 2])      # B relative to A = +native

    def test_rejection_rule_over_32_px_and_failure(self):
        frames = textured_frames(native=(0, 0))
        far = recc.ecc_estimate_frame(frames.array[0], rs.condition("B", v=(40, 0)))
        near = recc.ecc_estimate_frame(frames.array[0], rs.condition("B", v=(24, 0)))
        self.assertFalse(far["accepted"])
        self.assertEqual(far["correction"], [0, 0])
        self.assertTrue(near["accepted"])
        self.assertEqual(near["correction"], [24, 0])
        flat = np.full((1, 1024, 1024, 7), 128, np.uint8)
        flat[..., 6] = 0
        failed = recc.ecc_estimate_frame(flat[0], rs.condition("B", v=(8, 0)))
        self.assertFalse(failed["accepted"])
        self.assertEqual(failed["correction"], [0, 0])

    def test_label_free_switch(self):
        frames = textured_frames(native=(0, 0))
        recc.USE_LABEL_MASK = False
        try:
            est = recc.ecc_estimate_frame(frames.array[0], rs.condition("B", v=(8, 0)))
        finally:
            recc.USE_LABEL_MASK = True
        self.assertEqual(est["correction"], [8, 0])

    def test_dataset_rel_equals_oracle_inputs_for_integer_native_offset(self):
        frames = textured_frames(native=(3, 2))
        for ref, cond in (("B", rs.condition("B", v=(8, -4))), ("A", rs.condition("A", v=(8, -4)))):
            ds = rs.ReferenceTiles(frames)
            ds.set_condition(cond, "chrono_ecc_rel")
            oracle = rs.ReferenceTiles(frames)
            oracle.set_condition(cond, "chrono_oracle")
            for index in (0, 5, 15):
                x, y, mask, *_ = ds[index]
                xo, yo, masko, *_ = oracle[index]
                self.assertTrue(torch.equal(x, xo))
                self.assertTrue(torch.equal(mask, masko))
            self.assertAlmostEqual(np.mean([e["accepted"] for e in ds.corrections]), 1.0)


class RegressionAndStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        make_frames(cls.root / "frames", count=2)
        cls.original = load_original_study()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_panel(self, module, methods, name):
        out = self.root / name
        out.mkdir()
        conditions = [rs.condition("B", v=(8, 0)), rs.condition("A", v=(8, 0))]
        with cpu_as_cuda():
            frames = module.Frames(self.root / "frames")
            result = module.evaluate_panel(FakeModel(), frames, conditions, 8, methods, 0, out)
        return result, np.load(out / "per_image_counts.npz")

    def test_existing_methods_unchanged(self):
        methods = ("none", "chrono_none", "chrono_phase", "chrono_oracle")
        old, old_counts = self.run_panel(self.original, methods, "old")
        new, new_counts = self.run_panel(rs, methods, "new")
        self.assertEqual(sorted(old_counts.files), sorted(new_counts.files))
        for key in old_counts.files:
            np.testing.assert_array_equal(old_counts[key], new_counts[key])
        old["seconds"] = new["seconds"] = 0
        self.assertEqual(old["rows"], new["rows"])

    def test_new_methods_report_registration_stats_in_phase_format(self):
        result, counts = self.run_panel(rs, ("chrono_ecc", "chrono_ecc_rel", "chrono_phase"), "ecc")
        by_key = {r["key"]: r for r in result["rows"]}
        phase_keys = set(by_key["B_u0_0_v8_0_chrono_phase"]["registration"])
        for method in ("chrono_ecc", "chrono_ecc_rel"):
            row = by_key[f"B_u0_0_v8_0_{method}"]
            self.assertEqual(set(row["registration"]), phase_keys)
            self.assertEqual(counts[f"B_u0_0_v8_0_{method}"].shape, (2, 4))
        self.assertLess(by_key["B_u0_0_v8_0_chrono_ecc_rel"]["registration"]["median_synthetic_error_px"], 1.0)


def load_original_study():
    return load_original()


if __name__ == "__main__":
    unittest.main()
