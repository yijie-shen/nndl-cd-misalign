"""F4 acceptance tests: A'->B registration (03 spec, three items) plus direction/ORB checks."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_perturb import image_parameters, transform  # noqa: E402
import register_a_to_b as reg  # noqa: E402


def texture(seed, size=1024):
    """Multi-scale random texture with some sharp structures, 3 channels."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    for sigma, weight in ((2, 1.0), (6, 1.5), (16, 1.5)):
        noise = rng.standard_normal((size, size)).astype(np.float32)
        out += weight * cv2.GaussianBlur(noise, (0, 0), sigma) * sigma
    out = (out - out.min()) / (out.max() - out.min())
    img = (out * 255).astype(np.uint8)
    for _ in range(150):  # sharp rectangles: building-like corners for ORB
        x, y = rng.integers(0, size - 40, 2)
        w, h = rng.integers(8, 40, 2)
        img[y:y + h, x:x + w] = rng.integers(0, 256)
    return np.stack([img, np.roll(img, 3, 0), np.roll(img, 5, 1)], axis=-1)


def pair(seed, changed=True):
    """(A, B, label): B equals A except for an unrelated block inside the label."""
    a = texture(seed)
    b = a.copy()
    label = np.zeros(a.shape[:2], np.uint8)
    if changed:
        b[400:560, 300:520] = texture(seed + 99)[400:560, 300:520]
        label[400:560, 300:520] = 255
    return a, b, label


def mean_abs_diff(x, y, valid):
    keep = valid > 0
    return float(np.abs(x.astype(np.float32) - y.astype(np.float32))[keep].mean())


class RegistrationTests(unittest.TestCase):
    # 1. known translation / rotation / scale recovered, corner+centre error <= 0.2 px
    def test_ecc_recovers_known_transforms(self):
        a, b, label = pair(1)
        mask = reg.unchanged_mask(label)
        cases = {"T8": "T", "T16": "T", "R1": "R", "R2": "R", "S1.01": "S", "S1.02": "S"}
        for condition in cases:
            params = image_parameters("test_1.png")
            pert, valid, meta = transform(a, condition, params)
            warp, score = reg.register_ecc(pert, valid, b, mask, reg.ecc_motion(condition))
            error = reg.corner_center_error(meta, warp, a.shape[:2])
            self.assertLessEqual(error, 0.2, (condition, error))
            self.assertGreater(score, 0.9)

    def test_ecc_model_selection_by_family(self):
        self.assertEqual(reg.ecc_motion("T4"), cv2.MOTION_TRANSLATION)
        self.assertEqual(reg.ecc_motion("L8"), cv2.MOTION_TRANSLATION)
        self.assertEqual(reg.ecc_motion("R0.5"), cv2.MOTION_EUCLIDEAN)
        self.assertEqual(reg.ecc_motion("S1.01"), cv2.MOTION_AFFINE)

    # 2. direction: aligned A is much closer to the original A than the perturbed A' is
    def test_direction_aligned_a_is_closer_to_original_a(self):
        for seed in (2, 3, 4):
            a, b, label = pair(seed)
            name = f"test_{seed}.png"
            pert, valid, meta = transform(a, "T4", image_parameters(name))
            common = np.full(valid.shape, 255, np.uint8)
            warp, _ = reg.register_ecc(pert, valid, b, reg.unchanged_mask(label), reg.ecc_motion("T4"))
            aligned, aligned_valid = reg.apply_registration(pert, valid, warp, common)
            both = cv2.bitwise_and(valid, aligned_valid)
            before = mean_abs_diff(pert, a, both)
            after = mean_abs_diff(aligned, a, both)
            self.assertLessEqual(after, 0.5 * before, (seed, before, after))
            # reversed direction would double the displacement, not remove it
            wrong, _ = reg.apply_registration(pert, valid, cv2.invertAffineTransform(warp), common)
            self.assertGreater(mean_abs_diff(wrong, a, both), after)

    # 3. valid area = registered validity AND common valid, never larger than common
    def test_valid_is_intersection_and_not_larger_than_common(self):
        a, b, label = pair(5)
        pert, valid, meta = transform(a, "T8", image_parameters("test_5.png"))
        common = np.full(valid.shape, 255, np.uint8)
        common[:, :200] = 0
        common[900:, :] = 0
        warp, _ = reg.register_ecc(pert, valid, b, reg.unchanged_mask(label), reg.ecc_motion("T8"))
        _, aligned_valid = reg.apply_registration(pert, valid, warp, common)
        self.assertLessEqual(np.count_nonzero(aligned_valid), np.count_nonzero(common))
        self.assertEqual(np.count_nonzero((aligned_valid > 0) & (common == 0)), 0)
        warped_only = cv2.erode(cv2.warpAffine(valid, warp, valid.shape[::-1], flags=cv2.INTER_NEAREST),
                                np.ones((3, 3), np.uint8))
        self.assertEqual(np.count_nonzero((aligned_valid > 0) & (warped_only == 0)), 0)
        self.assertGreater(np.count_nonzero(aligned_valid), 0)
        self.assertLess(np.count_nonzero(aligned_valid), np.count_nonzero(common))

    # extras -------------------------------------------------------------------
    def test_unchanged_mask_excludes_dilated_label(self):
        label = np.zeros((200, 200), np.uint8)
        label[100, 100] = 255
        mask = reg.unchanged_mask(label)
        self.assertEqual(mask[100, 100], 0)
        self.assertEqual(mask[100 + 15, 100 + 15], 0)
        self.assertEqual(mask[100 + 16, 100], 255)
        self.assertEqual(mask[0, 0], 255)

    def test_orb_recovers_translation(self):
        a, b, label = pair(6, changed=False)
        pert, valid, meta = transform(a, "T8", image_parameters("test_6.png"))
        warp, score = reg.register_orb(pert, valid, b)
        self.assertLessEqual(reg.geometric_error(meta, warp, a.shape[:2]), 1.0)
        self.assertGreater(score, 0.3)

    def test_orb_failure_is_reported_not_raised(self):
        flat = np.full((256, 256, 3), 128, np.uint8)
        warp, score, message = reg.run_method("orb", "T4", flat, np.full((256, 256), 255, np.uint8),
                                              flat, np.zeros((256, 256), np.uint8), {"kind": "translation"})
        self.assertIsNone(warp)
        self.assertTrue(message)

    def test_failed_registration_keeps_perturbed_image(self):
        a, _, _ = pair(7, changed=False)
        valid = np.full(a.shape[:2], 255, np.uint8)
        aligned, aligned_valid = reg.apply_registration(a, valid, None, valid)
        np.testing.assert_array_equal(aligned, a)
        np.testing.assert_array_equal(aligned_valid, valid)


if __name__ == "__main__":
    unittest.main()
