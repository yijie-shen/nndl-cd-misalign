"""F3 acceptance tests: A-only misalignment augmentation (03 spec, five items)."""
import importlib.util
import random
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "BIT_CD"))
from datasets import data_utils as new  # noqa: E402
from datasets.CD_dataset import CDDataset  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bit_data_utils_original", ROOT / "tests" / "fixtures" / "bit_data_utils_original.py")
original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(original)

SIZE = 256


def texture(seed, size=SIZE):
    """Band-limited random texture, strictly positive (min >= 1) so a 0 band is detectable."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size, 3), np.float32)
    for c in range(3):
        noise = rng.standard_normal((size, size)).astype(np.float32)
        out[..., c] = cv2.GaussianBlur(noise, (0, 0), 3.0)
    out -= out.min()
    out /= out.max()
    return (1 + out * 253).astype(np.uint8)


def sample(seed):
    a, b = texture(seed), texture(seed + 1000)
    label = np.zeros((SIZE, SIZE), np.uint8)
    label[60:140, 80:170] = 1
    return a, b, label


def run(aug, seed, a, b, label):
    random.seed(seed)
    imgs, labels = aug.transform([a, b], [label], to_tensor=True)
    return imgs, labels


def make_aug(cls, **kw):
    return cls(img_size=SIZE, with_random_hflip=True, with_random_vflip=True,
               with_scale_random_crop=True, with_random_blur=True, **kw)


class F3Tests(unittest.TestCase):
    # 1. default parameters == original pipeline, bit for bit
    def test_default_matches_original_code(self):
        for seed in range(25):
            a, b, label = sample(seed)
            ref_imgs, ref_labels = run(make_aug(original.CDDataAugmentation), seed, a, b, label)
            imgs, labels = run(make_aug(new.CDDataAugmentation), seed, a, b, label)
            for x, y in zip(ref_imgs + ref_labels, imgs + labels):
                self.assertTrue(torch.equal(x, y))

    def test_default_consumes_no_extra_randomness(self):
        a, b, label = sample(0)
        aug_ref, aug_new = make_aug(original.CDDataAugmentation), make_aug(new.CDDataAugmentation)
        random.seed(5)
        for _ in range(4):
            aug_ref.transform([a, b], [label])
        state_ref = random.random()
        random.seed(5)
        for _ in range(4):
            aug_new.transform([a, b], [label])
        self.assertEqual(state_ref, random.random())

    def test_zero_ranges_with_positive_prob_are_disabled(self):
        a, b, label = sample(1)
        ref = run(make_aug(original.CDDataAugmentation), 3, a, b, label)
        got = run(make_aug(new.CDDataAugmentation, a_misalign_prob=1.0), 3, a, b, label)
        for x, y in zip(ref[0] + ref[1], got[0] + got[1]):
            self.assertTrue(torch.equal(x, y))

    # 2. enabled: B and label are bit-identical to the disabled run
    def test_enabled_leaves_b_and_label_untouched(self):
        changed_a = 0
        for seed in range(25):
            a, b, label = sample(seed)
            off_imgs, off_labels = run(make_aug(new.CDDataAugmentation), seed, a, b, label)
            aug = make_aug(new.CDDataAugmentation, a_misalign_prob=1.0,
                           a_misalign_max_shift=16, a_misalign_max_rot=2)
            on_imgs, on_labels = run(aug, seed, a, b, label)
            self.assertTrue(torch.equal(off_imgs[1], on_imgs[1]))
            self.assertTrue(torch.equal(off_labels[0], on_labels[0]))
            changed_a += int(not torch.equal(off_imgs[0], on_imgs[0]))
        self.assertGreater(changed_a, 20)

    def test_probability_gate(self):
        aug = make_aug(new.CDDataAugmentation, a_misalign_prob=0.5, a_misalign_max_shift=8)
        a, b, label = sample(0)
        random.seed(0)
        hits = 0
        n = 2000
        for _ in range(n):
            aug.transform([a, b], [label], to_tensor=False)
            hits += int(aug.last_a_misalign != (0.0, 0.0, 0.0))
        self.assertLess(abs(hits / n - 0.5), 0.05)

    # 3. applied shift and rotation are inside the allowed ranges and really applied
    def test_drawn_parameters_within_range(self):
        random.seed(11)
        mags, rots = [], []
        for _ in range(5000):
            dx, dy, th = new.draw_a_misalign(1.0, 16.0, 2.0)
            mags.append(np.hypot(dx, dy))
            rots.append(th)
        self.assertLessEqual(max(mags), 16.0 + 1e-9)
        self.assertGreater(max(mags), 15.0)
        self.assertLessEqual(max(np.abs(rots)), 2.0 + 1e-9)
        self.assertGreater(min(rots), -2.0 - 1e-9)
        self.assertGreater(max(rots), 1.8)
        self.assertLess(min(rots), -1.8)
        # direction coverage: all four quadrants are used
        random.seed(12)
        quads = {(dx > 0, dy > 0) for dx, dy, _ in (new.draw_a_misalign(1.0, 8.0, 0.0) for _ in range(500))}
        self.assertEqual(len(quads), 4)

    def test_phase_correlation_recovers_applied_shift(self):
        img = texture(7)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        window = cv2.createHanningWindow((SIZE, SIZE), cv2.CV_32F)
        for dx, dy in [(8.0, 0.0), (0.0, -8.0), (5.3, 6.1), (-11.2, 7.7), (3.4, -15.0), (16.0, 0.0)]:
            warped = new.apply_a_misalign(img, dx, dy, 0.0)
            gw = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
            (mx, my), _ = cv2.phaseCorrelate(gray, gw, window)
            self.assertLessEqual(abs(mx - dx), 0.5, (dx, dy, mx, my))
            self.assertLessEqual(abs(my - dy), 0.5, (dx, dy, mx, my))
            self.assertLessEqual(np.hypot(mx, my), 16.0 + 0.5)

    def test_rotation_angle_applied_and_in_range(self):
        img = texture(8)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        for theta in (-2.0, -1.0, 0.7, 2.0):
            warped = new.apply_a_misalign(img, 0.0, 0.0, theta)
            gw = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
            warp = np.eye(2, 3, dtype=np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-8)
            _, warp = cv2.findTransformECC(gray, gw, warp, cv2.MOTION_EUCLIDEAN, crit, None, 5)
            # findTransformECC returns the map that takes template coords to input coords
            measured = np.degrees(np.arctan2(warp[1, 0], warp[0, 0]))
            self.assertAlmostEqual(abs(measured), abs(theta), delta=0.1)
            self.assertLessEqual(abs(measured), 2.0 + 0.1)

    def test_shift_direction_is_dx_right_dy_down(self):
        img = np.zeros((SIZE, SIZE, 3), np.uint8)
        img[100:110, 100:110] = 200
        out = new.apply_a_misalign(img, 7.0, 3.0, 0.0)
        ys, xs = np.nonzero(out[..., 0] == 200)
        self.assertEqual((xs.min(), ys.min()), (107, 103))

    # 4. reflection fill: no pure-0 band from border filling
    def test_no_zero_band_from_padding(self):
        for dx, dy, th in [(16, 0, 0), (0, -16, 0), (-11.3, 11.3, 2), (0, 0, 2), (0, 0, -2), (12, 12, -2)]:
            img = texture(9)
            self.assertGreater(img.min(), 0)
            out = new.apply_a_misalign(img, dx, dy, th)
            self.assertGreater(out.min(), 0, (dx, dy, th))
            self.assertEqual(int((out == 0).sum()), 0)
        # also through the full transform
        aug = make_aug(new.CDDataAugmentation, a_misalign_prob=1.0,
                       a_misalign_max_shift=16, a_misalign_max_rot=2)
        a, b, label = sample(3)
        random.seed(0)
        for _ in range(30):
            imgs, _ = aug.transform([a, b], [label], to_tensor=False)
            self.assertGreater(np.asarray(imgs[0]).min(), 0)

    # 5. fixed seed => two runs identical
    def test_same_seed_same_output(self):
        a, b, label = sample(4)
        for _ in range(3):
            first = run(make_aug(new.CDDataAugmentation, a_misalign_prob=0.5,
                                 a_misalign_max_shift=16, a_misalign_max_rot=2), 21, a, b, label)
            second = run(make_aug(new.CDDataAugmentation, a_misalign_prob=0.5,
                                  a_misalign_max_shift=16, a_misalign_max_rot=2), 21, a, b, label)
            for x, y in zip(first[0] + first[1], second[0] + second[1]):
                self.assertTrue(torch.equal(x, y))

    # dataset level: train only, val/test off
    def test_dataset_wiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("A", "B", "label", "list"):
                (root / sub).mkdir()
            a, b, label = sample(5)
            Image.fromarray(a).save(root / "A" / "x.png")
            Image.fromarray(b).save(root / "B" / "x.png")
            Image.fromarray(label * 255).save(root / "label" / "x.png")
            (root / "list" / "train.txt").write_text("x.png\n")

            def get(**kw):
                random.seed(2)
                ds = CDDataset(str(root), SIZE, split="train", label_transform="norm", **kw)
                return ds[0]

            off = get(is_train=True)
            on = get(is_train=True, a_misalign_prob=1.0, a_misalign_max_shift=16, a_misalign_max_rot=2)
            self.assertTrue(torch.equal(off["B"], on["B"]))
            self.assertTrue(torch.equal(off["L"], on["L"]))
            self.assertFalse(torch.equal(off["A"], on["A"]))
            ev_off = get(is_train=False)
            ev_on = get(is_train=False, a_misalign_prob=1.0, a_misalign_max_shift=16, a_misalign_max_rot=2)
            for key in ("A", "B", "L"):
                self.assertTrue(torch.equal(ev_off[key], ev_on[key]))


if __name__ == "__main__":
    unittest.main()
