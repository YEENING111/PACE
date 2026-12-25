"""CPU regression tests for DINOv2 proposal noise and linear ranking."""
import hashlib
import unittest

import numpy as np
from scipy.special import expit
import torch

from vjepa_navsim import dino_policy as dino


class DinoTests(unittest.TestCase):
    def test_seed_42_full_draw(self):
        self.assertEqual((dino.ALPHA, dino.WIDTH, dino.CANDIDATES), (0.90, 384, 1536))
        tokens = ["0123456789abcdef", "123456789abcdef"]
        state = torch.random.get_rng_state()
        noise = dino.make_noise(tokens)
        self.assertEqual(noise.shape, (2, 1536, 384))
        self.assertEqual(noise.dtype, torch.float32)
        self.assertEqual(noise.device.type, "cpu")
        self.assertEqual(hashlib.sha256(noise[0].numpy().astype("<f4").tobytes()).hexdigest(),
                         "8a6082ac5d63dc80c79a848392fbaabaed0975221350d15e366e04721fd2bda8")
        self.assertFalse(torch.equal(noise[0], noise[1]))
        self.assertTrue(torch.equal(noise, dino.make_noise(tokens[::-1]).flip(0)))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_weighted_probabilities(self):
        z = torch.randn(12, 1536, 5, generator=torch.Generator().manual_seed(27))
        weights = (1.0, 5.0, 0.1, 5.0, 1.0)
        self.assertEqual(dino.WEIGHTS, weights)
        weighted = expit(z.numpy().astype(np.float64)) * weights
        nc, dac, ep, ttc, com = np.moveaxis(weighted, -1, 0)
        expected = torch.from_numpy((nc + dac + (ep + ttc + com)).argmax(axis=1))
        index = dino.select(z)
        self.assertTrue(torch.equal(index, expected))

    def test_equal_dac_and_ttc_gains_choose_first(self):
        z = torch.zeros(1, 1536, 5)
        z[0, 6, 3] = 2.0
        z[0, 19, 1] = 2.0
        self.assertEqual(dino.select(z).item(), 6)

    def test_grouped_fp64_sum_preserves_small_ep_gain(self):
        z = torch.zeros(1, 1536, 5)
        z[..., 1] = z[..., 4] = 100.0
        z[..., 3] = -100.0
        z[0, 23, 2] = 2.0 ** -47
        self.assertEqual(dino.select(z).item(), 23)

    def test_linear_ranking_tie_breaking(self):
        z = torch.full((4, 1536, 5), -10.0)
        z[0, 0, :2] = 10.0
        z[0, 1535, 1:] = 10.0
        z[1, 1, 0] = -9.0
        z[2, [17, 940]] = 10.0
        z[3] = 0.0
        z[3, 800, 2] = 1e-6
        self.assertEqual(dino.select(z).tolist(), [1535, 1, 17, 800])

    def test_input_shapes(self):
        for shape in [(1, 256, 5), (1, 1024, 5), (1, 1536, 4), (1536, 5)]:
            with self.assertRaises(ValueError):
                dino.select(torch.zeros(shape))
        for tokens in ([], "abc"):
            with self.assertRaises(ValueError):
                dino.make_noise(tokens)


if __name__ == "__main__":
    unittest.main()
