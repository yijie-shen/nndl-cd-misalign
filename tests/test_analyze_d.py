"""L1 (A0): unit tests for tools/analyze_d.py (D1-D5 statistics with hand-built confusion matrices)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import analyze_d as ad  # noqa: E402
from make_perturb import CONDITIONS  # noqa: E402

DRAW = ad.bootstrap_draws()


def cm_with_f1(f, seed=0, n=128, total=1000):
    """(n,2,2) confusions, tp=total-k, fp=fn=k so that F1 = 1 - k/total (k jittered per original)."""
    rng = np.random.default_rng(seed)
    k = np.clip(np.round((1 - f) * total * (1 + rng.uniform(-.1, .1, n))), 0, total).astype(np.int64)
    out = np.zeros((n, 2, 2), np.int64)
    out[:, 1, 1], out[:, 0, 1], out[:, 1, 0], out[:, 0, 0] = total - k, k, k, 100000
    return out


def make_groups(tag, clean=.9, p1=None, p2=None, p3=None, seed=0):
    p1, p2, p3 = p1 or {}, p2 or {}, p3 or {}
    groups = {}
    for protocol, table in (("P1", p1), ("P2", p2), ("P3", p3)):
        for i, condition in enumerate(CONDITIONS):
            value = clean if condition == "clean" else table.get(condition, clean)
            groups[(tag, protocol, condition)] = cm_with_f1(value, seed + i) if condition != "clean" else cm_with_f1(clean, seed)
    return groups


class StatsTests(unittest.TestCase):
    def test_f1_zero_denominator_is_zero(self):
        self.assertEqual(ad.f1_point(np.zeros((128, 2, 2), np.int64)), 0.0)
        cm = np.zeros((128, 2, 2), np.int64)
        cm[:, 0, 0] = 5
        self.assertEqual(ad.f1_point(cm), 0.0)

    def test_draws_are_fixed_and_shared(self):
        a, b = ad.bootstrap_draws(), ad.bootstrap_draws()
        self.assertEqual(a.shape, (2000, 128))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(a.min() >= 0 and a.max() < 128)

    def test_fs_known_value(self):
        g = make_groups("m", clean=.9, p1={"T8": .5}, p2={"T8": .88})
        fs = ad.model_summary(g, "m", DRAW)["FS"]["T8"]
        self.assertAlmostEqual(fs["point"], (0.4 - 0.02) / 0.4, delta=0.01)
        self.assertGreater(fs["ci95"][0], 0.5)
        self.assertEqual(ad.d1_verdict(fs), "consistent")

    def test_fs_zero_denominator_is_null_not_error(self):
        g = make_groups("m", clean=.9, p1={"T4": .9}, p2={"T4": .85})
        # identical clean/P1 groups -> L_P1 = 0
        g[("m", "P1", "T4")] = g[("m", "P1", "clean")].copy()
        fs = ad.model_summary(g, "m", DRAW)["FS"]["T4"]
        self.assertIsNone(fs["point"])
        self.assertEqual(fs["flag"], "zero_denominator")
        self.assertEqual(ad.d1_verdict(fs), "undefined")

    def test_d1_inconsistent_when_p2_loss_matches_p1(self):
        g = make_groups("m", clean=.9, p1={"T8": .6}, p2={"T8": .62})
        self.assertEqual(ad.d1_verdict(ad.model_summary(g, "m", DRAW)["FS"]["T8"]), "inconsistent")

    def test_d1_summary_wording(self):
        self.assertIn("both", ad.d1_summary({"a": "consistent", "b": "consistent"}))
        self.assertIn("only for: a", ad.d1_summary({"a": "consistent", "b": "inconsistent"}))
        self.assertIn("seed0", ad.d1_summary({"a": "inconsistent", "b": "inconsistent"}))

    def test_loss_onset(self):
        rows = {"T1": {"loss": 0.1, "loss_ci95": [-0.2, 0.3]}, "T2": {"loss": 2.5, "loss_ci95": [-1, 5]},
                "T4": {"loss": 2.5, "loss_ci95": [1.0, 4.0]}, "T8": {"loss": 5, "loss_ci95": [4, 6]}}
        self.assertEqual(ad.loss_onset(rows), "T4")
        self.assertIsNone(ad.loss_onset({"T16": {"loss": 1.9, "loss_ci95": [1.5, 2.3]}}))

    def test_d2(self):
        self.assertTrue(ad.d2(87.4, "bit_seed1")["passed"])
        self.assertFalse(ad.d2(87.2, "bit_seed1")["passed"])
        self.assertFalse(ad.d2(85.5, "base_seed0")["passed"])
        self.assertIsNone(ad.d2(80.0, "bit_aug8_seed0")["passed"])


class RecoveryTests(unittest.TestCase):
    def two_seed_groups(self):
        g = {}
        for tag, seed in (("s0", 0), ("s1", 50)):
            g.update(make_groups(tag, clean=.9, p2={"T16": .6, "R2": .7}, seed=seed))
        return g

    def test_identical_model_has_zero_recovery(self):
        g = make_groups("base", clean=.9, p2={"T16": .6, "R2": .7})
        for key in list(g):
            g[("same",) + key[1:]] = g[key].copy()
        result = ad.d3(g, ["base"], "same", DRAW)
        for condition, row in result["R_by_condition"].items():
            if row["baseline_loss"] != 0:
                self.assertAlmostEqual(row["R"]["point"], 0.0, places=12)
                self.assertAlmostEqual(row["R"]["ci95"][0], 0.0, places=12)
                self.assertAlmostEqual(row["R"]["ci95"][1], 0.0, places=12)
        self.assertEqual(result["verdict"], "ineffective")
        self.assertAlmostEqual(result["delta_clean"], 0.0, places=12)

    def test_zero_baseline_loss_gives_null(self):
        g = make_groups("base", clean=.9, p2={"T16": .6})          # R1 etc. have zero loss
        g.update(make_groups("aug", clean=.9, p2={"T16": .85}))
        g[("base", "P2", "R1")] = g[("base", "P1", "clean")].copy()     # exactly no loss
        result = ad.d3(g, ["base"], "aug", DRAW)
        row = result["R_by_condition"]["R1"]
        self.assertEqual(row["baseline_loss"], 0.0)
        self.assertIsNone(row["R"]["point"])
        self.assertEqual(row["R"]["flag"], "zero_denominator")

    def test_effective_partial_ineffective(self):
        base = self.two_seed_groups()
        cases = {"eff": (.9, .8, "effective"),        # recovers most of a 30-point loss, no clean cost
                 "part": (.9, .68, "partially_effective"),   # R ~ .27
                 "bad": (.9, .62, "ineffective"),
                 "costly": (.88, .85, "ineffective")}  # R high but clean cost 2 points
        for name, (clean, p2_t16, expected) in cases.items():
            g = dict(base)
            g.update(make_groups(name, clean=clean, p2={"T16": p2_t16}, seed=7))
            result = ad.d3(g, ["s0", "s1"], name, DRAW)
            self.assertEqual(result["verdict"], expected, (name, result["R_by_condition"]["T16"]))

    def test_baseline_is_mean_of_seeds(self):
        g = self.two_seed_groups()
        g.update(make_groups("a", clean=.9, p2={"T16": .8}, seed=3))
        result = ad.d3(g, ["s0", "s1"], "a", DRAW)
        pts = [ad.f1_point(g[(t, "P1", "clean")]) - ad.f1_point(g[(t, "P2", "T16")]) for t in ("s0", "s1")]
        self.assertAlmostEqual(result["R_by_condition"]["T16"]["baseline_loss"], np.mean(pts), places=9)

    def test_d4_recovery_bounds_and_zero_denominator(self):
        clean, raw = cm_with_f1(.9, 1), cm_with_f1(.5, 2)
        full = ad.d4(clean, raw, clean.copy(), DRAW)
        self.assertAlmostEqual(full["Rec"]["point"], 1.0, places=12)
        none = ad.d4(clean, raw, raw.copy(), DRAW)
        self.assertAlmostEqual(none["Rec"]["point"], 0.0, places=12)
        degenerate = ad.d4(clean, clean.copy(), clean.copy(), DRAW)
        self.assertIsNone(degenerate["Rec"]["point"])
        self.assertEqual(ad.d4_verdict(full["Rec"]), "effective")
        self.assertEqual(ad.d4_verdict(none["Rec"]), "ineffective")
        self.assertEqual(ad.d4_verdict(degenerate["Rec"]), "ineffective")

    def test_seed_fluctuation_of_identical_seeds_is_zero(self):
        g = make_groups("a", clean=.9, p2={"T16": .7})
        for key in list(g):
            g[("b",) + key[1:]] = g[key].copy()
        out = ad.seed_fluctuation(g, "a", "b", DRAW)
        self.assertEqual(out["clean_f1_diff"]["point"], 0.0)
        self.assertEqual(out["T16"]["p2_loss_diff"], 0.0)


class GroupPathTests(unittest.TestCase):
    def test_multiple_roots_and_alias(self):
        import tempfile
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            (Path(b) / "v3p_own_P2_T4").mkdir()
            (Path(b) / "v3p_own_P2_T4" / "cm_per_image.npz").write_bytes(b"x")
            (Path(a) / "v3p_new_P1_T4").mkdir()
            (Path(a) / "v3p_new_P1_T4" / "cm_per_image.npz").write_bytes(b"x")
            self.assertEqual(ad.group_path([a, b], "bit_seed0", "P2", "T4", alias={"bit_seed0": "own"}),
                             Path(b) / "v3p_own_P2_T4")
            self.assertEqual(ad.group_path([a, b], "new", "P1", "T4"), Path(a) / "v3p_new_P1_T4")
            self.assertEqual(ad.group_path(a, "missing", "P1", "T4"), Path(a) / "v3p_missing_P1_T4")


class RegistrationTests(unittest.TestCase):
    def test_log_summary_reports_both_failure_definitions(self):
        rows = [
            {"method": "ecc", "condition": "T16", "failure": "1", "failure_native": "0", "converged": "1", "rejected": "0", "seconds_cpu": "0.1"},
            {"method": "ecc", "condition": "T16", "failure": "1", "failure_native": "0", "converged": "1", "rejected": "0", "seconds_cpu": "0.3"},
            {"method": "ecc", "condition": "T16", "failure": "0", "failure_native": "", "converged": "1", "rejected": "0", "seconds_cpu": "0.2"},
            {"method": "ecc", "condition": "T16", "failure": "1", "failure_native": "1", "converged": "0", "rejected": "1", "seconds_cpu": "0.4"},
        ]
        out = ad.registration_log_summary(rows)["ecc"]["T16"]
        self.assertEqual(out["images"], 4)
        self.assertAlmostEqual(out["failure_rate_v2"], 0.75)
        self.assertAlmostEqual(out["failure_rate_native_adjusted"], 1 / 3)      # row without V7 excluded
        self.assertEqual(out["native_images"], 3)
        self.assertAlmostEqual(out["non_convergence_rate"], 0.25)
        self.assertAlmostEqual(out["rejected_rate"], 0.25)
        self.assertAlmostEqual(out["median_cpu_seconds"], 0.25)

    def test_log_summary_without_native_column_values(self):
        rows = [{"method": "orb", "condition": "T4", "failure": "1", "failure_native": "", "converged": "1", "seconds_cpu": "1"}]
        out = ad.registration_log_summary(rows)["orb"]["T4"]
        self.assertIsNone(out["failure_rate_native_adjusted"])

    def test_region_confusion_counts_inside_valid_only(self):
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for d in ("labels", "valid", "pred"):
                (tmp / d).mkdir()
            label = np.zeros((1024, 1024), np.uint8)
            label[:512, :] = 255
            valid = np.zeros((1024, 1024), np.uint8)
            valid[:, :512] = 255
            Image.fromarray(label).save(tmp / "labels" / "o.png")
            Image.fromarray(valid).save(tmp / "valid" / "o.png")
            pred = np.zeros((1024, 1024), np.uint8)
            pred[:256, :] = 255                       # half of the label found, no false alarms
            for row in range(4):
                for col in range(4):
                    Image.fromarray(pred[row * 256:(row + 1) * 256, col * 256:(col + 1) * 256]).save(tmp / "pred" / f"o_{row}_{col}.png")
            cm = ad.region_confusion(tmp / "pred", tmp / "labels", tmp / "valid", ["o.png"])[0]
            self.assertEqual(cm.tolist(), [[512 * 512, 0], [256 * 512, 256 * 512]])


class ReproductionTest(unittest.TestCase):
    """Validation-stage numbers: FS(T8)=0.9872, CI [0.9792, 0.9937] (skipped without the local results/)."""
    def test_bit_seed0_validation_numbers(self):
        results = ROOT / "results" / "v3p_download"
        if not (results / "v3p_own_P2_T8" / "cm_per_image.npz").exists():
            self.skipTest("local results not present")
        groups, _ = ad.load_groups(results, ["own"])
        fs = ad.model_summary(groups, "own", DRAW)["FS"]["T8"]
        self.assertLessEqual(abs(fs["point"] - 0.9872), 0.005)
        self.assertLessEqual(abs(fs["ci95"][0] - 0.9792), 0.005)
        self.assertLessEqual(abs(fs["ci95"][1] - 0.9937), 0.005)
        self.assertEqual(ad.d1_verdict(fs), "consistent")


if __name__ == "__main__":
    unittest.main()
