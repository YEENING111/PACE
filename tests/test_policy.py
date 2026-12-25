"""CPU regression tests for V-JEPA proposal noise and linear ranking."""
import hashlib
import unittest

import torch

from vjepa_navsim import policy


class VjepaTests(unittest.TestCase):
    def test_seed_42_full_draw(self):
        self.assertEqual((policy.SEED, policy.ALPHA, policy.CANDIDATES), (42, 0.90, 768))
        tokens = ["0123456789abcdef", "123456789abcdef"]
        state = torch.random.get_rng_state()
        noise = policy.make_noise(tokens)
        self.assertEqual(noise.shape, (2, 768, 256))
        self.assertEqual(noise.dtype, torch.float32)
        self.assertEqual(noise.device.type, "cpu")
        self.assertEqual(hashlib.sha256(noise[0].numpy().astype("<f4").tobytes()).hexdigest(),
                         "135817dd4efdb85bdb334baa021c4cdc31f14c05cc8cbbd4c45948d07d0277de")
        self.assertFalse(torch.equal(noise[0], noise[1]))
        self.assertTrue(torch.equal(noise, policy.make_noise(tokens[::-1]).flip(0)))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_weighted_probabilities(self):
        z = torch.randn(12, 768, 5, generator=torch.Generator().manual_seed(17))
        weights = torch.tensor([0.5, 5.0, 0.25, 5.0, 1.0], dtype=torch.float64)
        expected = (z.double().sigmoid() @ weights).argmax(dim=1)
        self.assertTrue(torch.equal(policy.select(z), expected))

    def test_linear_ranking_tie_breaking(self):
        z = torch.full((4, 768, 5), -10.0)
        z[0, 3, :2] = 10.0
        z[0, 767, 1:] = 10.0
        z[1, 7, 0] = -9.0
        z[2, [11, 555]] = 10.0
        z[3] = 0.0
        z[3, 99, 2] = 1e-6
        self.assertEqual(policy.select(z).tolist(), [767, 7, 11, 99])

    def test_input_shapes(self):
        for shape in [(1, 256, 5), (1, 768, 4), (768, 5)]:
            with self.assertRaises(ValueError):
                policy.select(torch.zeros(shape))
        for tokens in ([], "abc"):
            with self.assertRaises(ValueError):
                policy.make_noise(tokens)


if __name__ == "__main__":
    unittest.main()
