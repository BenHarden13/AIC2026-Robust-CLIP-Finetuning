"""Core algorithmic and engineering regression tests for AIC2026 Robust CLIP Fine-Tuning.

Runnable with either `pytest -q` or `python -m unittest discover -s tests -v`.
"""
import math
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aic_clip.clip_vit import Attention, MLP, VisionTransformer
from aic_clip.crop_curriculum import crop_min_for_epoch
from aic_clip.data import JpegAug, train_transform
from aic_clip.model import ArcHead, LoRAAttention, LoRAMLP
from aic_clip.postprocess import build_graph, consistency_factor, propagate
from aic_clip.predict import sinkhorn_balance, views_from_spec
from aic_clip.score79_sam import Score79SAM
from aic_clip.train import hard_loss_mix
from aic_clip.view_cache import canonical_view


class CoreAlgorithmTests(unittest.TestCase):
    def test_crop_curriculum_schedule(self):
        # Epochs 1..7 hold at 0.7; epochs 8..14 ramp linearly to 0.9; epochs 15..20 hold at 0.9
        vals = [crop_min_for_epoch(0.7, 0.9, ep, 20, start_fraction=0.35, end_fraction=0.65) for ep in range(1, 21)]
        self.assertTrue(all(math.isclose(v, 0.7, abs_tol=1e-9) for v in vals[:7]))
        self.assertAlmostEqual(vals[7], 0.7, places=9)
        self.assertAlmostEqual(vals[13], 0.9, places=9)
        self.assertTrue(all(math.isclose(v, 0.9, abs_tol=1e-9) for v in vals[13:]))
        for a, b in zip(vals, vals[1:]):
            self.assertGreaterEqual(b, a - 1e-12)

    def test_sam_ascent_restore_and_nonfinite_rollback(self):
        torch.manual_seed(0)
        layer = torch.nn.Linear(8, 4)
        base_opt = torch.optim.SGD(layer.parameters(), lr=0.1)
        sam = Score79SAM(base_opt, layer.parameters(), rho=0.05, alpha=0.0)

        w0 = layer.weight.detach().clone()
        x = torch.randn(6, 8)
        y = torch.randint(0, 4, (6,))

        loss = F.cross_entropy(layer(x), y)
        loss.backward()
        sam.first_step()
        self.assertTrue(sam.active)
        self.assertFalse(torch.allclose(layer.weight, w0))

        # Non-finite second-pass gradient must restore perturbed weights cleanly
        layer.weight.grad = torch.full_like(layer.weight, float("nan"))
        with self.assertRaises(FloatingPointError):
            sam.second_step()
        self.assertFalse(sam.active)
        self.assertTrue(torch.allclose(layer.weight, w0, atol=1e-6))

        # Normal SAM step updates weights
        F.cross_entropy(layer(x), y).backward()
        sam.first_step()
        F.cross_entropy(layer(x), y).backward()
        sam.second_step()
        self.assertFalse(sam.active)
        self.assertEqual(sam.steps, 1)
        self.assertFalse(torch.allclose(layer.weight, w0))

    def test_chunked_graph_propagation_matches_dense(self):
        torch.manual_seed(42)
        n, d, c, k, power, alpha = 64, 32, 10, 7, 20.0, 0.45
        feats = F.normalize(torch.randn(n, d), dim=-1)
        probs = torch.randn(n, c).softmax(dim=-1)

        idx_chunk, w_chunk = build_graph(feats, k=k, power=power, chunk=13)
        out_chunk = propagate(probs, idx_chunk, w_chunk, alpha=alpha, iterations=2, chunk=13)

        sim = feats @ feats.T
        sim.fill_diagonal_(-1.0)
        vals, idx_dense = sim.topk(k, dim=1)
        w_dense = (vals * power).softmax(dim=1)

        q = probs.clone()
        for _ in range(2):
            nbr = (q[idx_dense] * w_dense.unsqueeze(-1)).sum(dim=1)
            q = (1.0 - alpha) * probs + alpha * nbr
        out_dense = q / q.sum(dim=1, keepdim=True)

        self.assertTrue(torch.equal(idx_chunk, idx_dense))
        self.assertTrue(torch.allclose(w_chunk, w_dense, atol=1e-6))
        self.assertTrue(torch.allclose(out_chunk, out_dense, atol=1e-6))
        self.assertTrue(torch.allclose(out_chunk.sum(dim=1), torch.ones(n), atol=1e-6))

    def test_consistency_factor_bounds(self):
        p = torch.tensor([[0.9, 0.1], [0.5, 0.5]])
        f_same = consistency_factor(p, p.clone(), strength=0.5)
        f_opp = consistency_factor(p, torch.tensor([[0.1, 0.9], [0.5, 0.5]]), strength=0.5)
        self.assertTrue(torch.allclose(f_same, torch.ones(2), atol=1e-6))
        self.assertLess(float(f_opp[0]), 1.0)
        self.assertGreaterEqual(float(f_opp[0]), 0.5)
        self.assertAlmostEqual(float(f_opp[1]), 1.0, places=6)

    def test_sinkhorn_balances_class_marginals(self):
        torch.manual_seed(7)
        n, c = 200, 10
        logits = torch.randn(n, c) + torch.linspace(-2.0, 2.0, c)
        balanced = sinkhorn_balance(logits.softmax(dim=-1), iters=30, strength=1.0)
        self.assertTrue(torch.allclose(balanced.sum(dim=1), torch.ones(n), atol=1e-4))
        self.assertTrue(torch.allclose(balanced.sum(dim=0), torch.full((c,), n / c), rtol=1e-2))

    def test_lora_identity_init_and_archead_margin_separation(self):
        torch.manual_seed(1)
        dim = 32
        x = torch.randn(4, 10, dim)

        attn = Attention(dim, heads=4)
        lora_attn = LoRAAttention(attn, rank=4, alpha=8, targets=("q", "k", "v", "o"))
        self.assertTrue(torch.allclose(attn(x), lora_attn(x), atol=1e-6))

        mlp = MLP(dim, hidden=64)
        lora_mlp = LoRAMLP(mlp, rank=4, alpha=8, targets=("fc", "proj"))
        self.assertTrue(torch.allclose(mlp(x), lora_mlp(x), atol=1e-6))

        head = ArcHead(dim=dim, classes=6, s=30.0, m=0.3, k=3, arc_type="cos")
        feat = torch.randn(4, dim, requires_grad=True)
        y = torch.tensor([0, 2, 5, 1])

        head.train()
        logits_plain = head(feat, target=None)
        logits_margin = head(feat, target=y)
        diff = (logits_plain - logits_margin).detach()
        for i, cls in enumerate(y.tolist()):
            self.assertAlmostEqual(float(diff[i, cls]), 9.0, places=4)
            for other in range(6):
                if other != cls:
                    self.assertAlmostEqual(float(diff[i, other]), 0.0, places=5)
        hard_loss_mix(logits_margin, y, ls=0.1, mix_lambda=0.5, gce_q=0.7).mean().backward()
        self.assertIsNotNone(feat.grad)
        self.assertTrue(torch.isfinite(feat.grad).all())

    def test_vit_bicubic_pos_interpolation(self):
        torch.manual_seed(0)
        vit = VisionTransformer(input_resolution=224, patch_size=32, width=64, layers=2, heads=4, output_dim=32)
        with torch.no_grad():
            for p in vit.parameters():
                torch.nn.init.normal_(p, std=0.02)
        for res in (224, 384, 448, 512):
            out = vit(torch.randn(2, 3, res, res))
            self.assertEqual(tuple(out.shape), (2, 32))
            self.assertTrue(torch.isfinite(out).all())

    def test_square_image_23_views_collapse_to_12_unique_geometries(self):
        spec = "center448,center448f,fivecrop448,fivecrop448f,fivecrop512,fivecrop512f,center512"
        all_views = []
        for part in spec.split(","):
            all_views.extend(views_from_spec(part, res_base=448))
        self.assertEqual(len(all_views), 23)
        unique_geoms = {
            tuple(sorted(canonical_view(name, 448, allow_alias=True).items()))
            for name, _, _, _ in all_views
        }
        self.assertEqual(len(unique_geoms), 12)

    def test_safeaug_and_jpeg_transform(self):
        img = Image.new("RGB", (500, 500), color=(120, 140, 100))
        tf = train_transform(res=448, crop_min=0.7, randaugment=2, randaug_mag=7, jpeg_aug=1.0)
        tensor = tf(img)
        self.assertEqual(tuple(tensor.shape), (3, 448, 448))
        self.assertTrue(torch.isfinite(tensor).all())
        self.assertIsInstance(JpegAug(50, 90, 1.0)(img), Image.Image)


if __name__ == "__main__":
    unittest.main()
