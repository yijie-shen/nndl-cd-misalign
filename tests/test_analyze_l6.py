import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import analyze_l6 as l6  # noqa: E402


class L6Tests(unittest.TestCase):
    def test_detection_rates_and_empty_bins(self):
        counts = {"T8": {"small_detected": 3, "small_total": 4, "medium_detected": 0, "medium_total": 0,
                         "large_detected": 5, "large_total": 5, "new_fp_near_gt": 1}}
        out = l6.detection_rates(counts)["T8"]
        self.assertEqual(out["small_rate"], 0.75)
        self.assertIsNone(out["medium_rate"])
        self.assertEqual(out["large_rate"], 1.0)
        self.assertEqual(out["new_fp_near_gt"], 1)


if __name__ == "__main__":
    unittest.main()


class P3LabelTests(unittest.TestCase):
    def test_p3_equals_p1_at_clean_and_differs_under_translation(self):
        import tempfile
        import numpy as np
        from PIL import Image
        from analyze import error_breakdown
        from make_perturb import CONDITIONS, image_parameters, transform
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rng = np.random.default_rng(0)
            for d in ("labels", "valid", "params"):
                (tmp / d).mkdir()
            label = np.zeros((1024, 1024), np.uint8)
            for k in range(6):                                   # a few separate buildings
                label[100 + 150 * k:140 + 150 * k, 200:260 + 20 * k] = 255
            Image.fromarray(label).save(tmp / "labels" / "o.png")
            Image.fromarray(np.full((1024, 1024), 255, np.uint8)).save(tmp / "valid" / "o.png")
            dummy = np.zeros((1024, 1024, 3), np.uint8)
            for condition in CONDITIONS:
                pred_dir = tmp / "res" / f"v3p_m_P3_{condition}" / "pred"
                pred_dir.mkdir(parents=True)
                pred = label > 0
                if condition != "clean":                         # a P3-perfect model: follows the perturbed frame
                    meta = transform(dummy, condition, image_parameters("o.png"))[2]
                    from warp_labels import warp_label
                    pred = warp_label(label, meta)[0] > 0
                for row in range(4):
                    for col in range(4):
                        tile = (pred[row * 256:(row + 1) * 256, col * 256:(col + 1) * 256] * 255).astype(np.uint8)
                        Image.fromarray(tile).save(pred_dir / f"o_{row}_{col}.png")
                if condition != "clean":
                    (tmp / "params" / condition).mkdir()
                    meta = transform(dummy, condition, image_parameters("o.png"))[2]
                    (tmp / "params" / condition / "o.json").write_text(__import__("json").dumps(meta))
            kw = dict(results=tmp / "res", label_dir=tmp / "labels", valid_dir=tmp / "valid",
                      original_names=["o.png"], prefix="v3p_m_P3_")
            p1 = error_breakdown(**kw)
            p3 = error_breakdown(**kw, label_for=l6.p3_label_provider(tmp / "labels", tmp / "params"))
            self.assertEqual(p1["clean"], p3["clean"])
            self.assertNotEqual(p1["T16"], p3["T16"])
            self.assertNotEqual(p1["R2"], p3["R2"])
            self.assertGreater(p1["T16"]["new_fp_near_gt"] + p1["T16"]["new_fn_near_boundary"], 0)   # wrong labels
            self.assertEqual(p3["T16"]["new_fp_near_gt"] + p3["T16"]["new_fp_far_gt"], 0)            # right labels
