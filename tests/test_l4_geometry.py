"""L4 + B2: review tests for the teammate's reference-geometry code (ref_stack/scripts) and the
equivalence between his reference-A query (common shift 0) and the NRCD P1 convention (plan v3.1, 2.2)."""
import hashlib
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref_stack" / "scripts"))
sys.path.insert(0, str(ROOT / "third_party" / "BIT_CD"))  # ref_stack expects ref_stack/upstream/BIT_CD
import reference_geometry as rg  # noqa: E402
import reference_study as rs  # noqa: E402
import reference_query_probe as probe  # noqa: E402
from tests.test_r0_threshold_counts import cpu_as_cuda, make_frames  # noqa: E402


def random_pair(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    y = (rng.random((1024, 1024)) > .8).astype(np.uint8)
    return a, b, y


class GeometryTests(unittest.TestCase):
    def test_translation_polarity_right_and_down(self):
        a = np.zeros((1024, 1024, 3), np.uint8)
        b = a.copy()
        label = np.zeros((1024, 1024), np.uint8)
        b[300, 400] = [9, 8, 7]
        # source = B when reference is A: positive v moves content right (+x) and down (+y)
        source, ref, _, _ = rg.sample(a, b, label, 256, 256, "A", (0, 0), (8, 3))
        ys, xs = np.nonzero(source[..., 0] == 9)
        self.assertEqual((ys[0] - 32 + 256, xs[0] - 32 + 256), (303, 408))
        # negative moves left/up
        source, _, _, _ = rg.sample(a, b, label, 256, 256, "A", (0, 0), (-8, -3))
        ys, xs = np.nonzero(source[..., 0] == 9)
        self.assertEqual((ys[0] - 32 + 256, xs[0] - 32 + 256), (297, 392))

    def test_label_follows_reference_shift_only(self):
        a, b, y = random_pair(1)
        _, _, target0, _ = rg.sample(a, b, y, 256, 256, "B", (0, 0), (0, 0))
        np.testing.assert_array_equal(target0, y[256:512, 256:512])
        for reference in ("A", "B"):
            # relative displacement v of the source never changes the target
            _, _, with_v, _ = rg.sample(a, b, y, 256, 256, reference, (0, 0), (16, -8))
            np.testing.assert_array_equal(with_v, target0)
            # common shift u moves the target exactly like T_u(Y): content right/down
            _, _, shifted, _ = rg.sample(a, b, y, 256, 256, reference, (8, -4), (0, 0))
            np.testing.assert_array_equal(shifted, y[256 + 4:512 + 4, 256 - 8:512 - 8])

    def test_reference_image_follows_u_and_is_unaffected_by_v(self):
        a, b, y = random_pair(2)
        for reference, image in (("A", a), ("B", b)):
            _, ref, _, _ = rg.sample(a, b, y, 256, 256, reference, (8, -4), (12, 12))
            np.testing.assert_array_equal(ref[32:288, 32:288], image[256 + 4:512 + 4, 256 - 8:512 - 8])

    def test_halo_does_not_wrap_and_fills_gray_or_zero(self):
        a, b, y = random_pair(3)
        a[:, -1] = 255
        y[:, -1] = 1
        # tile (0, 0) with the source shifted right by 8: nothing from the far-right column may appear
        source, ref, target, _ = rg.sample(a, b, y, 0, 0, "B", (0, 0), (0, 0))
        self.assertTrue(np.all(ref[:, :32] == 128) and np.all(ref[:32, :] == 128))   # halo outside the frame
        self.assertTrue(np.all(source[:, :32] == 128) and np.all(source[:32, :] == 128))
        source, _, _, _ = rg.sample(a, b, y, 0, 0, "A", (0, 0), (8, 0))
        self.assertTrue(np.all(source[32:288, 32:40] == 128))           # 8 px of newly exposed frame edge
        self.assertTrue(np.array_equal(source[32:288, 40:288], b[0:256, 0:248]))
        # label: shifted-in area is 0, not wrapped
        _, _, target, _ = rg.sample(a, b, y, 0, 768, "B", (-8, 0), (0, 0))
        self.assertTrue(np.all(target[:, -8:] == 0))
        _, _, target, _ = rg.sample(a, b, y, 0, 0, "B", (8, 0), (0, 0))
        self.assertTrue(np.all(target[:, :8] == 0))

    def test_neighbor_tile_context_comes_from_the_original_frame(self):
        a, b, y = random_pair(4)
        source, ref, _, _ = rg.sample(a, b, y, 256, 256, "B", (0, 0), (0, 0))
        np.testing.assert_array_equal(ref, b[224:544, 224:544])
        np.testing.assert_array_equal(source, a[224:544, 224:544])

    def test_scored_support_is_fixed_960_squared(self):
        a, b, y = random_pair(5)
        for reference in ("A", "B"):
            for u, v in (((0, 0), (0, 0)), ((8, -8), (-24, 0)), ((-8, 8), (16, 16))):
                total = sum(int(rg.sample(a, b, y, r * 256, c * 256, reference, u, v)[3].sum())
                            for r in range(4) for c in range(4))
                self.assertEqual(total, 960 * 960)

    def test_same_observation_inputs_are_byte_identical_swaps(self):
        a, b, y = random_pair(6)
        for vx, vy in ([0, 0], [8, 0], [6, 6], [16, 0], [24, 0], [-16, 8]):
            for row in range(4):
                for col in range(4):
                    xb = rg.sample(a, b, y, row * 256, col * 256, "B", (0, 0), (vx, vy))
                    xa = rg.sample(a, b, y, row * 256, col * 256, "A", (vx, vy), (-vx, -vy))
                    self.assertEqual(hashlib.sha256(xb[0].tobytes()).digest(), hashlib.sha256(xa[1].tobytes()).digest())
                    self.assertEqual(hashlib.sha256(xb[1].tobytes()).digest(), hashlib.sha256(xa[0].tobytes()).digest())
                    np.testing.assert_array_equal(xb[3], xa[3])

    def test_probe_identity_check_and_geometry_selfcheck_pass(self):
        self.assertEqual(probe.input_identity_check()["status"], "PASS")
        result = rg.self_check()
        self.assertTrue(all(v == "PASS" for k, v in result.items() if k != "fixed_support_pixels"))


class P1EquivalenceTests(unittest.TestCase):
    """B2 / plan 2.2: reference A, common shift 0 == NRCD P1 (B perturbed, A and label untouched), order swapped."""

    @staticmethod
    def p1_inputs(a, b, y, row, col, v):
        """S-stack P1 for an integer translation v: B' = shift(B, v) (zero filled), A and label untouched."""
        matrix = np.float32([[1, 0, v[0]], [0, 1, v[1]]])
        b_shift = cv2.warpAffine(b, matrix, (1024, 1024), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpAffine(np.full((1024, 1024), 255, np.uint8), matrix, (1024, 1024),
                               flags=cv2.INTER_NEAREST) > 0
        tile = (slice(row * 256, (row + 1) * 256), slice(col * 256, (col + 1) * 256))
        return a[tile], b_shift[tile], y[tile], valid[tile]

    def test_reference_a_zero_common_shift_equals_p1(self):
        a, b, y = random_pair(7)
        for v in ((8, 0), (0, -8), (6, 6), (16, 0), (-16, 12)):
            for row, col in ((0, 0), (1, 2), (3, 3)):
                a_t, b_shift, y_t, valid = self.p1_inputs(a, b, y, row, col, v)
                source, ref, target, _ = rg.sample(a, b, y, row * 256, col * 256, "A", (0, 0), v)
                core = (slice(32, 288), slice(32, 288))
                np.testing.assert_array_equal(ref[core], a_t)            # reference image = A, unchanged
                np.testing.assert_array_equal(target, y_t)               # label unchanged
                np.testing.assert_array_equal(source[core][valid], b_shift[valid])   # source = shifted B
                self.assertTrue(np.all(source[core][~valid] == 128))     # R stack fills gray, S stack fills 0

    def test_chrono_none_feeds_models_in_p1_order(self):
        """With chrono_none and reference A the model sees (A, B') — the P1 order; non-chrono sees (B', A)."""
        import tempfile
        seen = {}

        class Spy(torch.nn.Module):
            def __init__(self, name):
                super().__init__()
                self.name = name

            def forward(self, first, second):
                seen.setdefault(self.name, (first.detach().clone(), second.detach().clone()))
                return torch.zeros(first.shape[0], 2, first.shape[2], first.shape[3])

        with tempfile.TemporaryDirectory() as tmp, cpu_as_cuda():
            make_frames(Path(tmp) / "f", count=1)
            frames = rs.Frames(Path(tmp) / "f")
            a, b = frames.array[0][..., :3], frames.array[0][..., 3:6]
            cond = rs.condition("A", v=(8, 0))
            for method in ("none", "chrono_none"):
                rs.evaluate_panel(Spy(method), frames, [cond], 16, (method,), 0, None)
        a_patch = np.full((320, 320, 3), 128, np.uint8)
        a_patch[32:, 32:] = a[0:288, 0:288]
        b_shift = np.full((320, 320, 3), 128, np.uint8)
        b_shift[32:, 32 + 8:] = b[0:288, 0:280]
        to_t = lambda arr: torch.from_numpy(arr.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
        first, second = seen["chrono_none"]
        torch.testing.assert_close(first[0], to_t(a_patch))         # (A, B')  == P1 input order
        torch.testing.assert_close(second[0], to_t(b_shift))
        first, second = seen["none"]
        torch.testing.assert_close(first[0], to_t(b_shift))         # (B', A)  == swapped
        torch.testing.assert_close(second[0], to_t(a_patch))


if __name__ == "__main__":
    unittest.main()
