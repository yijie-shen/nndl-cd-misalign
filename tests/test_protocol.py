import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tools.make_perturb import CONDITIONS, image_parameters, inverse_affine, transform
from tools.compare_params import compare
from tools.warp_labels import warp_label
from tools.label_frame import best_boundary_offset, estimate_shift, decision
from tools.audit_whu import members, gray_tile
from tools.analyze_v3p import summaries
from tools.audit_s2looking import label as s2_label, v8_decision
from tools.common_valid_v3p import intersect_masks
from tools.eval_perturb import confusion, metrics, tile_from_origin
from tools import prepare_levir
from analyze import max_displacement
from register_baselines import register
from summarize_registration import paired_scores


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((1024, 1024, 3), np.uint8)
        self.image[200:800, 250:750] = [120, 180, 240]
        self.params = image_parameters("test_0.png")

    def test_zero_perturbation_and_clean_bytes(self):
        output, valid, _ = transform(self.image, "clean", self.params)
        np.testing.assert_array_equal(output, self.image)
        self.assertTrue(np.all(valid == 255))
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / "B.png"
            Image.fromarray(self.image).save(original)
            before = hashlib.sha256(original.read_bytes()).hexdigest()
            Image.fromarray(output).save(original)
            self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), before)

    def test_inverse_translation_and_validity(self):
        matrix = np.float32([[1, 0, 4], [0, 1, -3]])
        shifted = cv2.warpAffine(self.image, matrix, (1024, 1024))
        recovered = inverse_affine(shifted, matrix)
        np.testing.assert_array_equal(recovered[10:-10, 10:-10], self.image[10:-10, 10:-10])
        _, valid, meta = transform(self.image, "T4", self.params)
        self.assertLess(np.count_nonzero(valid), valid.size)
        self.assertAlmostEqual(np.hypot(meta["dx"], meta["dy"]), 4)

    def test_all_conditions_are_deterministic(self):
        for condition in CONDITIONS:
            first = transform(self.image, condition, image_parameters("test_0.png"))
            second = transform(self.image, condition, image_parameters("test_0.png"))
            self.assertEqual(hashlib.sha256(first[0].tobytes() + first[1].tobytes()).digest(),
                             hashlib.sha256(second[0].tobytes() + second[1].tobytes()).digest())

    def test_p2_parameters_match_except_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "p1", Path(tmp) / "p2"
            left.mkdir()
            right.mkdir()
            (left / "T4.json").write_text(json.dumps({"dx": 4, "reference": "A"}))
            (right / "T4.json").write_text(json.dumps({"dx": 4, "reference": "B"}))
            self.assertEqual(compare(left, right), 1)
            (right / "T4.json").write_text(json.dumps({"dx": 5, "reference": "B"}))
            with self.assertRaisesRegex(ValueError, "beyond reference"):
                compare(left, right)

    def test_label_warp_clean_and_t2_position(self):
        label = np.zeros((1024, 1024), np.uint8)
        label[200:240, 300:340] = 255
        label[0, 0] = 254
        clean, valid = warp_label(label, {"kind": "clean"})
        self.assertEqual(clean[0, 0], 0)
        np.testing.assert_array_equal(clean[200:240, 300:340], 255)
        self.assertTrue(np.all(valid == 255))
        matrix = [[1, 0, 4], [0, 1, -3]]
        shifted, shifted_valid = warp_label(label, {"kind": "translation", "matrix": matrix})
        image = np.zeros_like(label)
        image[200:240, 300:340] = 255
        warped_image = cv2.warpAffine(image, np.asarray(matrix, np.float32), (1024, 1024))
        np.testing.assert_array_equal(shifted, warped_image)
        self.assertEqual(shifted[197, 304], 255)
        self.assertEqual(shifted_valid[0, 0], 0)

    def test_label_frame_shift_and_positive_control_geometry(self):
        rng = np.random.default_rng(9)
        image = rng.random((256, 256), dtype=np.float32)
        label = np.zeros((256, 256), bool)
        for row in range(20, 220, 35):
            for col in range(20, 220, 35):
                label[row:row + 18, col:col + 18] = True
        image[label] = 1
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, -3]]), (256, 256))
        shift = estimate_shift(image, shifted, label)
        np.testing.assert_allclose(shift["phase"], [4, -3], atol=.5)
        o, pixels = best_boundary_offset(label, image)
        op, _ = best_boundary_offset(label, shifted)
        self.assertGreaterEqual(pixels, 2000)
        np.testing.assert_allclose(np.asarray(op) - o, [4, -3], atol=0)
        row = {"classification": "B", "o_b": [0, 0],
               "shift": {"ecc": [4, -3]}}
        self.assertEqual(decision([row])["decision"], "B_frame")

    def test_estimator_identical_images_are_exact_zero(self):
        image = np.random.default_rng(2026).random((128, 128), dtype=np.float32)
        shift = estimate_shift(image, image.copy(), np.zeros_like(image, dtype=bool))
        self.assertEqual(shift["ecc"], [0.0, 0.0])
        self.assertEqual(shift["phase"], [0.0, 0.0])

    def test_whu_tile_conversion_and_archive_members(self):
        rgb = np.zeros((2, 2, 3), np.uint8)
        rgb[0, 0] = [255, 255, 255]
        self.assertEqual(float(gray_tile(rgb)[0, 0]), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "whu.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for split in ("train", "test"):
                    archive.writestr(f"root/change_label/{split}/change_label.tif", b"x")
                    for year in ("2012", "2016"):
                        archive.writestr(f"root/{year}/whole_image/{split}/image/{year}_{split}.tif", b"x")
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(len(members(archive)), 6)

    def test_v3p_fs_uses_paired_original_bootstrap(self):
        clean = np.broadcast_to(np.array([[90, 0], [0, 10]]), (128, 2, 2)).copy()
        p1 = np.broadcast_to(np.array([[80, 10], [5, 5]]), (128, 2, 2)).copy()
        p2 = np.broadcast_to(np.array([[86, 4], [2, 8]]), (128, 2, 2)).copy()
        groups = {}
        for model in ("own", "author"):
            for protocol in ("P1", "P2", "P3"):
                for condition in CONDITIONS:
                    groups[(model, protocol, condition)] = clean if condition == "clean" else (p1 if protocol == "P1" else p2)
        draw = np.random.default_rng(2026).integers(0, 128, size=(2000, 128))
        result = summaries(groups, draw)
        self.assertEqual(result["preregistered_v3p_decision"], "frame_factor_dominant")
        self.assertGreaterEqual(result["own"]["FS"]["T8"]["point"], .5)
        self.assertEqual(result["own"]["FS"]["T8"]["valid_bootstrap_draws"], 2000)

    def test_s2looking_rgb_label_is_binary_after_grayscale(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "label1.png"
            rgb = np.zeros((2, 2, 3), np.uint8)
            rgb[0, 1] = [0, 0, 255]
            Image.fromarray(rgb).save(path)
            np.testing.assert_array_equal(s2_label(path), [[0, 255], [0, 0]])
        self.assertEqual(v8_decision(3, None, 9, 9), "include_descriptive_only")

    def test_p3_valid_region_intersection(self):
        old = np.array([[True, True], [False, True]])
        new = intersect_masks(old, [np.array([[True, False], [True, True]])])
        np.testing.assert_array_equal(new, [[True, False], [False, True]])

    def test_confusion_uses_only_common_valid_pixels(self):
        pred = np.array([[0, 1], [1, 0]], dtype=bool)
        label = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        valid = np.array([[1, 1], [0, 1]], dtype=np.uint8)
        cm = confusion(pred, label, valid)
        np.testing.assert_array_equal(cm, [[1, 0], [1, 1]])
        self.assertAlmostEqual(metrics(cm)["f1"], 2 / 3)
        self.assertEqual(tile_from_origin("test_7_2_3.png"), ("test_7.png", 2, 3))

    def test_rotation_and_scale_error_radius_use_corner_motion(self):
        self.assertGreater(max_displacement("R2"), 25)
        self.assertGreater(max_displacement("S1.02"), 14)

    def test_multiscale_ecc_recovers_large_translation(self):
        rng = np.random.default_rng(4)
        noise = rng.integers(0, 255, (512, 512), dtype=np.uint8)
        reference = cv2.cvtColor(cv2.GaussianBlur(noise, (21, 21), 0), cv2.COLOR_GRAY2RGB)
        for _ in range(40):
            x, y = rng.integers(5, 470, 2)
            width, height = rng.integers(10, 45, 2)
            color = tuple(map(int, rng.integers(40, 230, 3)))
            cv2.rectangle(reference, (int(x), int(y)), (int(x + width), int(y + height)), color, -1)
        shifted = cv2.warpAffine(reference, np.float32([[1, 0, 16], [0, 1, -10]]), (512, 512))
        _, _, estimated, _ = register(reference, shifted, np.full((512, 512), 255, np.uint8), "ecc_translation")
        np.testing.assert_allclose(estimated[:, 2], [-16, 10], atol=1)

    def test_recovery_scores_share_registered_valid_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("clean", "raw", "labels", "valid"):
                (root / folder).mkdir()
            label = np.zeros((1024, 1024), np.uint8)
            label[0, 0] = label[0, 1] = 255
            valid = np.zeros_like(label)
            valid[0, :2] = 255
            Image.fromarray(label).save(root / "labels" / "test_0.png")
            Image.fromarray(valid).save(root / "valid" / "test_0.png")
            for row in range(4):
                for col in range(4):
                    clean = np.zeros((256, 256), np.uint8)
                    raw = clean.copy()
                    if row == col == 0:
                        clean[0, :2] = 255
                        raw[0, 0] = 255
                    name = f"test_0_{row}_{col}.png"
                    Image.fromarray(clean).convert("1").save(root / "clean" / name)
                    Image.fromarray(raw).convert("1").save(root / "raw" / name)
            scores, pixels = paired_scores(root / "clean", root / "raw", root / "labels",
                                           root / "valid", ["test_0.png"])
            self.assertEqual(pixels, 2)
            np.testing.assert_allclose(scores, [100, 200 / 3])

    def test_prepare_one_original_into_sixteen_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "original"
            tiles = Path(tmp) / "tiles"
            for kind in ("A", "B", "label"):
                (root / kind).mkdir(parents=True)
                (tiles / kind).mkdir(parents=True)
                array = self.image if kind != "label" else np.zeros((1024, 1024), np.uint8)
                if kind == "label":
                    array[0, :3] = [156, 254, 255]
                Image.fromarray(array).save(root / kind / "test_0.png")
            (tiles / "list").mkdir()
            expected = prepare_levir.EXPECTED["test"]
            prepare_levir.EXPECTED["test"] = 1
            try:
                audit, _ = prepare_levir.audit_split("test", root, tiles)
            finally:
                prepare_levir.EXPECTED["test"] = expected
            self.assertEqual(audit["tiles"], 16)
            self.assertEqual(len((tiles / "list" / "test.txt").read_text().splitlines()), 16)
            self.assertTrue((tiles / "A" / "test_0_3_3.png").exists())
            self.assertEqual(audit["source_label_value_counts"]["156"], 1)
            self.assertEqual(audit["source_label_value_counts"]["254"], 1)
            with Image.open(tiles / "label" / "test_0_0_0.png") as image:
                self.assertEqual(np.asarray(image)[0, :3].tolist(), [0, 0, 255])

    def test_archive_triplet_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "split.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                for kind in ("A", "B", "label"):
                    zf.writestr(f"nested/train/{kind}/image.png", b"fake")
            target = Path(tmp) / "new" / "output"
            prepare_levir.extract_checked(archive, target)
            self.assertTrue((target / "B" / "image.png").exists())
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../escape.txt", b"bad")
            with self.assertRaisesRegex(ValueError, "unsafe zip member"):
                prepare_levir.extract_checked(archive, Path(tmp) / "bad")


if __name__ == "__main__":
    unittest.main()
