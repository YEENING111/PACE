"""CPU unit tests for PACE Stage 0-3 training components."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from vjepa_navsim import cli
from vjepa_navsim.decoder import VitCrossDecoder
from vjepa_navsim.scorer import TrajVitGatedScorer
from vjepa_navsim.train.geometry import from_displacement, smooth3, to_displacement, zigzag_mask
from vjepa_navsim.train.losses import drift_loss, scorer_loss
from vjepa_navsim.train.stage1 import PositivePool, filter_bidirectional_ec_chain
from vjepa_navsim.train.stage3 import decoder_optimizer
from vjepa_navsim.train.vae_train import FullTrajectoryVAE
from vjepa_navsim.train.vocab import BalancedVocabulary, N_CLASSES
from vjepa_navsim.v2.model import ScorerV2
from vjepa_navsim.vae import TrajectoryVAE


class TrainingPipelineTests(unittest.TestCase):
    def test_displacement_and_zigzag_detection(self):
        t = torch.linspace(1.0, 8.0, 8)
        smooth_traj = torch.stack([t, 0.1 * t.square()], dim=-1).unsqueeze(0)
        osc_traj = torch.stack([t, torch.tensor([0.8, -0.8, 0.8, -0.8, 0.8, -0.8, 0.8, -0.8])], dim=-1).unsqueeze(0)
        pair = torch.cat([smooth_traj, osc_traj], dim=0)
        torch.testing.assert_close(from_displacement(to_displacement(pair)), pair)
        flags = zigzag_mask(pair)
        self.assertEqual(flags.tolist(), [False, True])
        smoothed = smooth3(osc_traj)
        torch.testing.assert_close(smoothed[:, [0, -1]], osc_traj[:, [0, -1]])

    def test_stage0_vae_loss_and_decoder_export(self):
        torch.manual_seed(0)
        vae = FullTrajectoryVAE()
        xy = torch.randn(16, 8, 2).cumsum(dim=1)
        zz = torch.tensor([i % 3 == 0 for i in range(16)])
        labels = torch.arange(16) % N_CLASSES
        loss, metrics = vae.compute_loss(xy, zz, step=5000, maneuver_labels=labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in vae.parameters() if p.requires_grad))
        dec_sd = vae.decoder_state_dict()
        infer_vae = TrajectoryVAE()
        self.assertEqual(len(dec_sd), 80)
        infer_vae.load_state_dict(dec_sd, strict=True)

    def test_balanced_13_class_vocabulary(self):
        rng = np.random.default_rng(7)
        anchors = rng.standard_normal((260, 8, 2)).astype(np.float32)
        labels = np.repeat(np.arange(N_CLASSES, dtype=np.int64), 20)
        vocab = BalancedVocabulary(anchors, labels, sample_size=32)
        gen = torch.Generator().manual_seed(11)
        ids = vocab.sample_ids(generator=gen)
        self.assertEqual(ids.shape, (32,))
        self.assertEqual(len(set(ids.tolist())), 32)
        counts = np.bincount(labels[ids.numpy()], minlength=N_CLASSES)
        self.assertTrue(((counts >= 2) & (counts <= 3)).all())
        batch = vocab.sample(batch_size=4, generator=gen)
        self.assertEqual(batch.shape, (4, 32, 8, 2))

    def test_stage1_positive_pool_and_v2_chain_filter(self):
        pool = PositivePool(tolerance=1e-3, max_anchors=31)
        t = torch.linspace(1.0, 8.0, 8)
        good = torch.stack([t, 0.05 * t], dim=-1)
        zig = torch.stack([t, torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])], dim=-1)
        low = torch.stack([t, torch.zeros_like(t)], dim=-1)
        added = pool.admit("scene0", torch.stack([good, zig, low]), torch.tensor([1.0, 1.0, 0.8]))
        self.assertEqual(added, 1)
        cond, valid = pool.anchor_batch(["scene0", "scene1"], good.unsqueeze(0).expand(2, -1, -1))
        self.assertEqual(cond.shape, (2, 32, 8, 2))
        self.assertEqual(valid.sum(dim=1).tolist(), [2, 1])

        c0 = np.zeros((2, 8, 2), dtype=np.float32)
        c1 = np.ones((2, 8, 2), dtype=np.float32)
        edge = np.array([
            [True, False, False],
            [False, False, False],
            [False, False, True],
        ])
        kept = filter_bidirectional_ec_chain([c0, c1], [edge])
        self.assertEqual([len(k) for k in kept], [1, 1])

    def test_drift_loss_padding_invariance_and_gradients(self):
        torch.manual_seed(17)
        z = torch.randn(3, 16, 8, requires_grad=True)
        cond = torch.randn(3, 32, 8)
        unc = torch.randn(3, 32, 8)
        alpha = torch.tensor([0.5, 1.0, 1.6])
        valid = torch.arange(32)[None, :] < torch.tensor([1, 5, 32])[:, None]
        loss1, energy1 = drift_loss(z, cond, unc, alpha, valid)
        grad1 = torch.autograd.grad(loss1, z)[0]
        padded_cond = cond.masked_fill(~valid[:, :, None], 100.0)
        loss2, energy2 = drift_loss(z, padded_cond, unc, alpha, valid)
        grad2 = torch.autograd.grad(loss2, z)[0]
        self.assertTrue(torch.isfinite(loss1) and torch.isfinite(energy1))
        torch.testing.assert_close(grad1, grad2, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(energy1, energy2, rtol=1e-5, atol=1e-7)

    def test_stage2_scorer_losses_v1_and_v2(self):
        torch.manual_seed(21)
        ego = torch.randn(2, 20)
        xy = torch.randn(2, 10, 8, 2)
        scene = {"vit_prepool": torch.randn(2, 16, 1024), "vit_pooled": torch.randn(2, 4, 1024)}

        s1 = TrajVitGatedScorer(num_layers=2, prepool_layers=1)
        s1.train()
        logits_v1 = s1(xy, ego, scene, use_checkpoint=True)
        subs_v1 = torch.rand(2, 10, 5)
        subs_v1[0, 0, 0] = 0.5
        loss_v1, m1 = scorer_loss(logits_v1, subs_v1, benchmark="v1")
        loss_v1.backward()
        self.assertTrue(torch.isfinite(m1["loss"]) and torch.isfinite(m1["rank"]))

        s2 = ScorerV2()
        s2.train()
        logits_v2 = s2(xy, ego, scene, use_checkpoint=True)
        subs_v2 = torch.rand(2, 10, 8)
        loss_v2, m2 = scorer_loss(logits_v2, subs_v2, benchmark="v2")
        loss_v2.backward()
        self.assertTrue(torch.isfinite(m2["loss"]) and torch.isfinite(m2["rank"]))

    def test_stage3_frozen_front_and_decoder_step(self):
        torch.manual_seed(9)
        vae = FullTrajectoryVAE().eval().requires_grad_(False)
        scene = {"vit_prepool": torch.randn(2, 16, 256), "vit_pooled": torch.randn(2, 4, 256)}
        for t in scene.values():
            t.requires_grad_(False)
        decoder = VitCrossDecoder(d=128, num_layers=2, prepool_layers=1, num_heads=4,
                                  d_ffn=256, vit_dim=256)
        opt = decoder_optimizer(decoder, lr=1e-4, weight_decay=1e-3)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)

        ego = torch.randn(2, 20)
        cond_xy = torch.randn(2, 4, 8, 2)
        unc_xy = torch.randn(2, 8, 8, 2)
        valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
        with torch.no_grad():
            cond_z = vae.encode_xy(cond_xy.view(-1, 8, 2)).view(2, 4, 8)
            unc_z = vae.encode_xy(unc_xy.view(-1, 8, 2)).view(2, 8, 8)
        alpha = torch.tensor([0.8, 1.2])
        noise = torch.randn(2 * 8, 128)
        z = decoder(noise, alpha, input_state=ego, **scene, expand=8).view(2, 8, 8)
        loss, _ = drift_loss(z, cond_z, unc_z, alpha, valid)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in vae.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in decoder.parameters()))

    def test_train_cli_routes(self):
        for stage, expected in [
            ("stage0", "--reference-anchors"),
            ("stage1", "--explore-samples"),
            ("stage2", "--rollouts"),
            ("stage3", "--positive-bank"),
        ]:
            argv = ["pace", "train", stage, "--help"]
            with self.subTest(stage=stage), patch.object(sys, "argv", argv):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream), self.assertRaises(SystemExit) as done:
                    cli.main()
                self.assertEqual(done.exception.code, 0)
                self.assertIn(expected, stream.getvalue())

    def test_grid_mask_preserves_shape(self):
        from vjepa_navsim.train.grid_mask import GridMask
        mask = GridMask(rotate=15, prob=1.0).train()
        x = torch.ones(2, 4, 12, 64, 96)
        y = mask(x)
        self.assertEqual(y.shape, x.shape)
        self.assertLess(float(y.mean()), 1.0)
        mask.eval()
        torch.testing.assert_close(mask(x), x)


if __name__ == "__main__":
    unittest.main()
