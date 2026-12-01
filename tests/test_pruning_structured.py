"""Surgery tests on a toy network that mimics Ultralytics' Conv/Bottleneck structure.
Run: python -m unittest tests.test_pruning_structured -v   (no weights, no network)
"""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.yolo_world_v2_small.structured_channels_v1 import common, prune


class Conv(nn.Module):  # same attribute layout as ultralytics.nn.modules.conv.Conv
    def __init__(self, c1, c2, k=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, 1, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=1.0):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1, self.cv2 = Conv(c1, c_, 3), Conv(c_, c2, 3)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


def toy(seed=0):
    torch.manual_seed(seed)
    m = nn.Sequential(Conv(3, 16, 3), Bottleneck(16, 16, e=2.0), Bottleneck(16, 16, e=2.0),
                      Conv(16, 8, 1), Bottleneck(8, 8, e=4.0))
    for mod in m.modules():  # non-trivial BN stats so slicing mistakes would show
        if isinstance(mod, nn.BatchNorm2d):
            mod.weight.data.uniform_(0.2, 1.5); mod.bias.data.normal_(0, 0.2)
            mod.running_mean.normal_(0, 0.3); mod.running_var.uniform_(0.5, 2.0)
    return m.eval()


class StructuredPruning(unittest.TestCase):
    def test_discovery_skips_fused_and_grouped(self):
        m = toy()
        self.assertEqual(len(prune.find_bottlenecks(m)), 3)
        del m[1].cv1.bn
        self.assertEqual(len(prune.find_bottlenecks(m)), 2)  # fused-like block ignored
        m[2].cv2.conv = nn.Conv2d(32, 16, 3, padding=1, groups=2)
        self.assertEqual(len(prune.find_bottlenecks(m)), 1)

    def test_surgery_is_exact_when_removed_channels_are_dead(self):
        """Make the lowest-scoring hidden channels produce exactly 0 (BN gamma=beta=0 ->
        SiLU(0)=0). Removing them must then not change the output at all: this checks
        every slice (conv out, BN stats, next conv in) without any tolerance games."""
        m = toy()
        for _, b in prune.find_bottlenecks(m):
            n = b.cv1.conv.out_channels
            dead = torch.arange(0, n, 2)                   # half of the channels
            b.cv1.bn.weight.data[dead] = 0.0; b.cv1.bn.bias.data[dead] = 0.0
        x = torch.randn(2, 3, 20, 24)
        ref = m(x)
        pruned = copy.deepcopy(m)
        rep = prune.prune_model(pruned, fraction=0.5, score="bn_gamma", multiple=1, min_channels=1)
        self.assertTrue(torch.allclose(pruned(x), ref, atol=1e-6))
        self.assertLess(rep["params_after"], rep["params_before"])

    def test_shapes_and_widths(self):
        m = toy()
        rep = prune.prune_model(m, fraction=0.25, multiple=8, min_channels=8)
        for name, k in rep["widths"].items():
            blk = dict(m.named_modules())[name]
            self.assertEqual(blk.cv1.conv.out_channels, k)
            self.assertEqual(blk.cv1.bn.num_features, k)
            self.assertEqual(blk.cv2.conv.in_channels, k)
            self.assertEqual(blk.cv2.conv.out_channels, blk.cv1.conv.in_channels)  # block I/O unchanged
        out = m(torch.randn(1, 3, 16, 16))
        self.assertTrue(torch.isfinite(out).all())

    def test_fraction_zero_is_identity(self):
        m = toy(); ref = copy.deepcopy(m); x = torch.randn(1, 3, 16, 16)
        prune.prune_model(m, fraction=0.0)
        self.assertTrue(torch.equal(m(x), ref(x)))

    def test_min_channels_and_multiple(self):
        self.assertEqual(prune.kept_width(64, 0.9, 8, 16), 16)
        self.assertEqual(prune.kept_width(64, 0.2, 8, 8) % 8, 0)
        self.assertEqual(prune.kept_width(8, 0.5, 8, 8), 8)
        with self.assertRaises(ValueError):
            prune.prune_model(toy(), fraction=1.0)

    def test_selection_keeps_highest_scores_in_order(self):
        keep = prune.select_keep(torch.tensor([0.1, 5.0, 0.3, 4.0, 0.2]), 2)
        self.assertEqual(keep.tolist(), [1, 3])

    def test_artifact_roundtrip_via_apply_widths(self):
        src = toy(); work = copy.deepcopy(src)
        rep = prune.prune_model(work, fraction=0.5, multiple=4, min_channels=4)
        with tempfile.TemporaryDirectory() as d:
            art = prune.save_artifact(work, rep, Path(d) / "m.pt", baseline_sha256="x")
            payload = prune.load_artifact(art)
            fresh = toy()                                   # architecture from "baseline"
            prune.apply_widths(fresh, payload["config"]["widths"])
            fresh.load_state_dict(payload["state_dict"], strict=True)
            x = torch.randn(2, 3, 16, 16)
            self.assertTrue(torch.allclose(fresh.eval()(x), work(x), atol=1e-6))
            # wrong architecture must fail loudly
            other = nn.Sequential(Conv(3, 4, 1))
            with self.assertRaises(KeyError):
                prune.apply_widths(other, payload["config"]["widths"])

    def test_deterministic(self):
        a, b = toy(), toy()
        ra = prune.prune_model(a, fraction=0.3); rb = prune.prune_model(b, fraction=0.3)
        self.assertEqual(prune.config_hash(ra), prune.config_hash(rb))
        for (k, v), (_, w) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertTrue(torch.equal(v, w), k)


class ContractHelpers(unittest.TestCase):
    def test_validate_result(self):
        ok = {"boxes": [[0, 0, 5, 5]], "scores": [0.9], "class_ids": [1]}
        common.validate_result(ok)
        empty = {"boxes": [], "scores": [], "class_ids": []}
        common.validate_result(empty)
        for bad in ({"boxes": [[0, 0, 0, 5]], "scores": [0.9], "class_ids": [1]},
                    {"boxes": [[0, 0, 5, np.nan]], "scores": [0.9], "class_ids": [1]},
                    {"boxes": [[0, 0, 5, 5]], "scores": [0.9, 0.1], "class_ids": [1]}):
            with self.assertRaises(AssertionError):
                common.validate_result(bad)

    def test_parity_identical_is_perfect(self):
        from models.yolo_world_v2_small.structured_channels_v1.evaluate import parity
        det = {"images": [{"image_id": 1, "boxes": [[0, 0, 10, 10], [20, 20, 40, 40]],
                           "scores": [0.9, 0.5], "class_ids": [0, 1]}]}
        p = parity(det, det, 0.25)
        self.assertEqual((p["recall_vs_baseline"], p["precision_vs_baseline"]), (1.0, 1.0))
        self.assertAlmostEqual(p["mean_matched_iou"], 1.0, places=6)
        shifted = {"images": [{"image_id": 1, "boxes": [[0, 0, 10, 10]], "scores": [0.9], "class_ids": [1]}]}
        p = parity(shifted, det, 0.25)  # same box, wrong class -> no match
        self.assertEqual(p["matched"], 0)

    def test_split_is_disjoint_and_deterministic(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.json"
            f.write_text(json.dumps({"annotations": [{"image_id": i} for i in range(100)], "categories": []}))
            s1 = common.select_image_ids(f, 1000, 0, "select"); s2 = common.select_image_ids(f, 1000, 0, "select")
            t = common.select_image_ids(f, 1000, 0, "test")
            self.assertEqual(s1, s2); self.assertFalse(set(s1) & set(t)); self.assertEqual(len(s1) + len(t), 100)


if __name__ == "__main__":
    unittest.main()
