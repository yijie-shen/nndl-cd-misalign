"""B1: --swap-inputs in tools/eval_perturb.py. Off => identical to the original script."""
import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "BIT_CD"))
sys.path.insert(0, str(ROOT / "tools"))
import eval_perturb as new  # noqa: E402
from models.networks import define_G  # noqa: E402


def load_original():
    spec = importlib.util.spec_from_file_location("eval_perturb_original",
                                                  ROOT / "tests" / "fixtures" / "eval_perturb_original.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BIT = ROOT / "third_party" / "BIT_CD"
    return module


def make_data(root, tiles=3):
    rng = np.random.default_rng(0)
    for sub in ("A", "B", "label", "list"):
        (root / sub).mkdir()
    names = []
    for i in range(tiles):
        name = f"test_{i}_0000_0000.png"
        names.append(name)
        base = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        Image.fromarray(base).save(root / "A" / name)
        Image.fromarray(np.roll(base, 7, 1) // 2 + 40).save(root / "B" / name)
        label = np.zeros((256, 256), np.uint8)
        label[60 + i * 10:120, 80:150] = 255
        Image.fromarray(label).save(root / "label" / name)
    (root / "list" / "test.txt").write_text("\n".join(names) + "\n")


def make_checkpoint(path, net_name, seed):
    torch.manual_seed(seed)
    net = define_G(argparse.Namespace(net_G=net_name, pretrained_backbone=False), gpu_ids=[])
    # a non-trivial classifier so predictions are not constant
    for p in net.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.2)
    torch.save({"model_G_state_dict": net.state_dict()}, path)


def run(module, data, ckpt, net, out, extra=()):
    argv = ["eval_perturb.py", "--data", str(data), "--checkpoint", str(ckpt), "--net", net,
            "--output", str(out), "--device", "cpu", *extra]
    old = sys.argv
    sys.argv = argv
    try:
        module.main()
    finally:
        sys.argv = old


def read(out):
    metrics = json.loads((out / "metrics.json").read_text())
    for key in ("checkpoint", "git_revision"):
        metrics.pop(key, None)
    cm = np.load(out / "cm_per_image.npz")
    preds = {p.name: p.read_bytes() for p in sorted((out / "pred").glob("*.png"))}
    return metrics, cm["cm"], preds


class SwapInputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data = root / "levir_256"
        cls.data.mkdir()
        make_data(cls.data)
        cls.root = root
        cls.original = load_original()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_forward_pair(self):
        net = lambda x, y: ("net", x, y)
        self.assertEqual(new.forward_pair(net, 1, 2), ("net", 1, 2))
        self.assertEqual(new.forward_pair(net, 1, 2, False), ("net", 1, 2))
        self.assertEqual(new.forward_pair(net, 1, 2, True), ("net", 2, 1))

    def test_off_is_identical_to_original_script(self):
        ckpt = self.root / "bit.pt"
        make_checkpoint(ckpt, "base_transformer_pos_s4_dd8_dedim8", 1)
        run(self.original, self.data, ckpt, "base_transformer_pos_s4_dd8_dedim8", self.root / "orig_out")
        run(new, self.data, ckpt, "base_transformer_pos_s4_dd8_dedim8", self.root / "new_out")
        m0, cm0, p0 = read(self.root / "orig_out")
        m1, cm1, p1 = read(self.root / "new_out")
        self.assertEqual(m0, m1)
        self.assertNotIn("swap_inputs", m1)
        np.testing.assert_array_equal(cm0, cm1)
        self.assertEqual(p0, p1)

    def test_swap_flag_is_wired_and_marks_metrics(self):
        ckpt = self.root / "bit2.pt"
        make_checkpoint(ckpt, "base_transformer_pos_s4_dd8_dedim8", 2)
        run(new, self.data, ckpt, "base_transformer_pos_s4_dd8_dedim8", self.root / "bit_swap", ("--swap-inputs",))
        metrics = json.loads((self.root / "bit_swap" / "metrics.json").read_text())
        self.assertIs(metrics["swap_inputs"], True)

    def test_bit_logits_depend_on_input_order(self):
        # BIT's learned positional encoding makes the output order-dependent (Base CNN does not).
        torch.manual_seed(4)
        net = define_G(argparse.Namespace(net_G="base_transformer_pos_s4_dd8_dedim8", pretrained_backbone=False),
                       gpu_ids=[]).eval()
        a, b = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            straight = new.forward_pair(net, a, b)
            swapped = new.forward_pair(net, a, b, True)
            self.assertTrue(torch.equal(swapped, net(b, a)))
        self.assertGreater((straight - swapped).abs().max().item(), 1e-4)

    def test_base_cnn_swap_is_exactly_symmetric(self):
        ckpt = self.root / "base.pt"
        make_checkpoint(ckpt, "base_resnet18", 3)
        run(new, self.data, ckpt, "base_resnet18", self.root / "base_plain")
        run(new, self.data, ckpt, "base_resnet18", self.root / "base_swap", ("--swap-inputs",))
        plain, swapped = read(self.root / "base_plain"), read(self.root / "base_swap")
        np.testing.assert_array_equal(plain[1], swapped[1])
        self.assertEqual(plain[2], swapped[2])
        self.assertEqual(plain[0]["metrics"], swapped[0]["metrics"])


if __name__ == "__main__":
    unittest.main()
