import unittest
from unittest.mock import patch
import numpy as np
from vjepa_navsim.v2.sequence import choose, chord25, CausalSelector
from vjepa_navsim.v2.select import groups, select_segment


class TestSelection(unittest.TestCase):
    def test_timestamp_order(self):
        order = groups(np.arange(6), np.array(list("aaabba")),
                       np.array([500000, 0, 2000000, 500000, 0, 1000000]))
        self.assertEqual([s.tolist() for s in order], [[1, 0, 5], [2], [4, 3]])

    def test_soft_ec_and_reset(self):
        u = np.log([.9, .86])
        l = np.full((2, 8), 9.)
        self.assertEqual(choose(l, u, [0, 1]), 1)
        self.assertEqual(choose(l, np.log([.9, .3]), [0, 1]), 0)
        xy = np.zeros((2, 8, 2))
        stream = CausalSelector()
        def roll(x, h, va):
            return np.zeros((len(x), 41, 11))
        with patch("vjepa_navsim.v2.sequence.simulate", roll), patch("vjepa_navsim.v2.sequence.overlap_ec", return_value=np.array([0, 1])):
            def step(log, t):
                return stream.select(log, t, np.zeros(4), xy, l, u)[0]
            self.assertEqual([step("a", 0), step("a", 500000), step("a", 1500000), step("b", 0)],
                             [0, 1, 0, 0])
            with self.assertRaises(ValueError):
                step("b", 0)
            # The first choice initializes the stream. EC then changes the next pick.
            rows = select_segment((
                np.array([1, 0]), ["a", "a"], [0, 500000], np.zeros((2, 20)),
                np.stack([xy, xy]), np.stack([l, l]), np.stack([u, u]),
            ))
            self.assertEqual(rows, [(1, 0, -1), (0, 1, 1)])

    def test_stopped_heading(self):
        np.testing.assert_array_equal(chord25(np.zeros((1, 8, 2))), np.zeros((1, 8)))


if __name__ == "__main__":
    unittest.main()
