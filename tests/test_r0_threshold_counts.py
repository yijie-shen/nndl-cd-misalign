"""R0: --threshold-counts in ref_stack/scripts/reference_study.py (CPU harness; the real run needs CUDA).

Default off must give results identical to the teammate's original evaluate_panel; with the option on, the
usual counts stay identical and per_image_counts_thresholds.npz holds the nine threshold levels.
"""
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "ref_stack" / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "third_party" / "BIT_CD"))  # ref_stack expects ref_stack/upstream/BIT_CD (not vendored)
import study  # noqa: E402
import reference_study as new  # noqa: E402


def load_original():
    spec = importlib.util.spec_from_file_location("reference_study_original",
                                                  ROOT / "tests" / "fixtures" / "ref_reference_study_original.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeModel(torch.nn.Module):
    """logit difference = scaled mean colour difference: gives a spread of probabilities."""
    def forward(self, source, ref):
        d = (source - ref).mean(1) * 4.0
        return torch.stack([-d / 2, d / 2], dim=1)


def make_frames(root, count=2):
    rng = np.random.default_rng(5)
    for sub in ("A", "B", "label"):
        (root / sub).mkdir(parents=True)
    for i in range(count):
        base = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
        other = np.clip(base.astype(int) + rng.integers(-60, 60, base.shape), 0, 255).astype(np.uint8)
        label = np.zeros((1024, 1024), np.uint8)
        label[100 + i * 50:600, 200:700] = 255
        Image.fromarray(base).save(root / "A" / f"t{i}.png")
        Image.fromarray(other).save(root / "B" / f"t{i}.png")
        Image.fromarray(label).save(root / "label" / f"t{i}.png")


class cpu_as_cuda:
    """Run the CUDA-only evaluation code on CPU."""
    def __enter__(self):
        real_zeros = torch.zeros

        def zeros(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return real_zeros(*args, **kwargs)
        self.patches = [
            mock.patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self),
            mock.patch("torch.zeros", zeros),
            mock.patch.object(study, "loader", lambda dataset, batch=32, training=False, seed=2026:
                              DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0)),
        ]
        for p in self.patches:
            p.start()

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


class ThresholdCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        make_frames(cls.root / "frames")
        cls.conditions = [new.condition("B", v=(8, 0)), new.condition("A", v=(0, 0))]
        cls.original = load_original()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def evaluate(self, module, name, **kwargs):
        out = self.root / name
        out.mkdir()
        with cpu_as_cuda():
            frames = module.Frames(self.root / "frames")
            module.evaluate_panel(FakeModel(), frames, self.conditions, 8, ("none",), 0, out, **kwargs)
        return out

    def test_default_off_identical_to_original_and_no_extra_file(self):
        out_old = self.evaluate(self.original, "old")
        out_new = self.evaluate(new, "new_off")
        old, cur = np.load(out_old / "per_image_counts.npz"), np.load(out_new / "per_image_counts.npz")
        self.assertEqual(sorted(old.files), sorted(cur.files))
        for key in old.files:
            np.testing.assert_array_equal(old[key], cur[key])
        self.assertFalse((out_new / "per_image_counts_thresholds.npz").exists())
        a, b = [__import__("json").loads((o / "metrics.json").read_text()) for o in (out_old, out_new)]
        a.pop("seconds"), b.pop("seconds")
        self.assertEqual(a, b)

    def test_on_keeps_counts_and_adds_nine_thresholds(self):
        out_off = self.evaluate(new, "off")
        out_on = self.evaluate(new, "on", threshold_counts=True)
        off, on = np.load(out_off / "per_image_counts.npz"), np.load(out_on / "per_image_counts.npz")
        for key in off.files:
            np.testing.assert_array_equal(off[key], on[key])
        thr = np.load(out_on / "per_image_counts_thresholds.npz")
        np.testing.assert_allclose(thr["thresholds"], [.1, .2, .3, .4, .5, .6, .7, .8, .9])
        for key in off.files:
            counts = thr[key]
            self.assertEqual(counts.shape, (9, 2, 4))
            np.testing.assert_array_equal(counts[4], off[key])           # 0.5 == argmax
            self.assertTrue(np.all(counts.sum(2) == 960 * 960))        # same scored pixels at every level
            predicted_positive = counts[:, :, 1] + counts[:, :, 3]
            self.assertTrue(np.all(np.diff(predicted_positive, axis=0) <= 0))  # higher threshold, fewer positives
            self.assertGreater(predicted_positive[0].sum(), predicted_positive[-1].sum())

    def test_logit_cuts_match_probability_thresholds(self):
        for t, cut in zip(new.THRESHOLDS, new.LOGIT_CUTS):
            self.assertAlmostEqual(1 / (1 + math.exp(-cut)), t, places=12)
        self.assertEqual(new.LOGIT_CUTS[4], 0.0)


if __name__ == "__main__":
    unittest.main()
