import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fig_style as fs  # noqa: E402


class StyleTests(unittest.TestCase):
    def test_widths_fonts_and_embedding(self):
        fs.apply()
        for width, expected in (("single", 3.5), ("double", 7.16)):
            fig, ax = fs.figure(width)
            self.assertAlmostEqual(fig.get_size_inches()[0], expected)
            ax.plot([0, 1], [0, 1])
            ax.set_xlabel(fs.axis_label("Translation", "px"))
            ax.set_ylabel(fs.axis_label("Change-class F1", "%"))
            with tempfile.TemporaryDirectory() as tmp:
                path = fs.save(fig, Path(tmp) / "f.pdf")
                data = path.read_bytes()
                self.assertTrue(data.startswith(b"%PDF"))
                self.assertIn(b"/FontFile2", data)        # TrueType (Type 42) font program embedded
                self.assertNotIn(b"/Type3", data)         # no bitmap Type 3 fonts

    def test_too_wide_and_png_rejected(self):
        with self.assertRaises(ValueError):
            fs.figure(8.0)
        fig, ax = fs.figure("single")
        with self.assertRaises(ValueError):
            fs.save(fig, "x.png")

    def test_small_text_is_caught(self):
        fs.apply()
        fig, ax = fs.figure("single")
        ax.text(0.5, 0.5, "tiny", fontsize=6)
        self.assertTrue(fs.fonts_below_minimum(fig))
        with self.assertRaises(ValueError):
            fs.save(fig, "never.pdf")

    def test_default_text_meets_minimum_and_panel_labels(self):
        fs.apply()
        fig, axes = fs.figure("double", cols=3)
        for ax in axes:
            ax.plot([0, 1], [1, 0])
            ax.set_xlabel(fs.axis_label("Shift", "px"))
            ax.legend(["a"])
        labels = fs.panel_labels(axes)
        self.assertEqual(len(labels), 3)
        self.assertEqual([t.get_text() for ax in axes for t in ax.texts], ["(a)", "(b)", "(c)"])
        self.assertEqual(fs.fonts_below_minimum(fig), [])

    def test_axis_label(self):
        self.assertEqual(fs.axis_label("Translation", "px"), "Translation (px)")
        self.assertEqual(fs.axis_label("Frame share"), "Frame share")
        with self.assertRaises(ValueError):
            fs.axis_label("")


if __name__ == "__main__":
    unittest.main()
