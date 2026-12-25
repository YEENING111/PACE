"""Run each planner's single-pass predict path on CPU with synthetic network outputs."""
from contextlib import nullcontext
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from vjepa_navsim import dino_model, dino_policy, model, policy


class SinglePassTests(unittest.TestCase):
    def check_planner(self, module, sampler, count, width):
        planner = module.Planner.__new__(module.Planner)
        planner.device = torch.device("cpu")
        planner.front = Mock()
        planner.front.encode.return_value = {"vit_prepool": torch.zeros(1), "vit_pooled": torch.zeros(1)}
        latent = torch.zeros(count, 8)
        planner.decoder = Mock(return_value=latent)
        xy = torch.arange(count * 16, dtype=torch.float32).reshape(count, 8, 2)
        planner.vae = Mock()
        planner.vae.decode.return_value = xy
        logits = torch.zeros(1, count, 5)
        logits[0, -1] = torch.arange(1, 6, dtype=torch.float32)
        tokens = ["0123456789abcdef"]
        rgb = torch.zeros(1, dtype=torch.uint8).expand(1, 16, 384, 672, 3)
        ego = torch.zeros(1, 20)
        if module is dino_model:
            planner.front.scorer.return_value = logits
            extra = (np.zeros((1, 4, 26)),)
        else:
            planner.front.scorer.return_value = dict(zip(policy.HEAD_NAMES, logits.unbind(-1)))
            extra = ()

        with patch.object(torch.cuda, "device", return_value=nullcontext()),              patch.object(torch, "autocast", return_value=nullcontext()),              patch.object(dino_model, "ray_tables", return_value=(torch.zeros(1),)),              patch.object(module, "select", wraps=module.select) as rank:
            result = planner.predict(tokens, rgb, ego, *extra)

        planner.front.encode.assert_called_once()
        planner.decoder.assert_called_once()
        planner.vae.decode.assert_called_once()
        planner.front.scorer.assert_called_once()
        rank.assert_called_once()
        draws, alpha = planner.decoder.call_args.args
        self.assertEqual(draws.shape, (count, width))
        self.assertTrue(torch.equal(draws, sampler.make_noise(tokens)[0]))
        self.assertEqual(planner.decoder.call_args.kwargs["expand"], count)
        self.assertAlmostEqual(alpha.item(), sampler.ALPHA, places=6)
        self.assertTrue(torch.equal(planner.vae.decode.call_args.args[0], latent))
        self.assertTrue(torch.equal(planner.front.scorer.call_args.args[0], xy.unsqueeze(0)))
        self.assertTrue(torch.equal(rank.call_args.args[0], logits))
        self.assertEqual(set(result), {"xy", "index", "logits"})
        self.assertEqual(result["index"].tolist(), [count - 1])
        self.assertTrue(torch.equal(result["xy"], xy[-1:]))
        self.assertTrue(torch.equal(result["logits"], logits[:, -1]))

    def test_vjepa(self):
        self.check_planner(model, policy, 768, 256)

    def test_dino(self):
        self.check_planner(dino_model, dino_policy, 1536, 384)


if __name__ == "__main__":
    unittest.main()
