"""Validate NavTest v2 inputs and score checks without the simulator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from vjepa_navsim.v2.evaluate import check_scores, load_predictions


class EvaluationTests(unittest.TestCase):
    def test_load_uses_poses_and_ignores_selection_flags(self):
        poses = np.zeros((2, 8, 3))
        poses[1, :, 2] = np.linspace(-0.5, 0.5, 8)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.npz"
            np.savez(path, tokens=["b", "a"], poses=poses, ec=np.array([None], dtype=object))
            with self.assertRaises(ValueError):
                load_predictions(path)
            tokens, actual = load_predictions(path, allow_subset=True)
            self.assertEqual(tokens, ["b", "a"])
            np.testing.assert_array_equal(actual, poses)

    def test_reject_duplicate_or_invalid_predictions(self):
        poses = np.zeros((2, 8, 3))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.npz"
            for tokens, values in ((["a", "a"], poses), (["a", "b"], poses[..., :2]),
                                   (["a", "b"], np.full_like(poses, np.nan))):
                np.savez(path, tokens=tokens, poses=values)
                with self.assertRaises(ValueError):
                    load_predictions(path, allow_subset=True)

    def test_gate_and_ec_weighting(self):
        metrics = np.ones((5, 8))
        metrics[0, 4] = metrics[1, 4] = metrics[2, 4] = 0
        metrics[3, 0] = 0
        metrics[4, 0] = 0.5
        ec = np.array([np.nan, 0, 1, 1, 1])
        scores = np.array([9 / 14, 9 / 16, 11 / 16, 0, 0.5])
        check_scores(metrics, ec, scores)
        with self.assertRaises(RuntimeError):
            check_scores(metrics, ec, np.zeros(5))
        with self.assertRaises(ValueError):
            check_scores(metrics, np.full(5, -1), scores)


if __name__ == "__main__":
    unittest.main()
