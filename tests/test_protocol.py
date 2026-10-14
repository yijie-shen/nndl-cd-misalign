import hashlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tools.make_perturb import CONDITIONS, image_parameters, inverse_affine, transform
from tools.eval_perturb import confusion, metrics, tile_from_origin
from tools import prepare_levir
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze import max_displacement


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
