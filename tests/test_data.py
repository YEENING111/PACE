"""Small data and scoring checks without sensor files or the simulator."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from vjepa_navsim.evaluate import central_poses, load_predictions, pdms100
from vjepa_navsim.prepare import frame_paths, state_vector


class InputTests(unittest.TestCase):
    def test_camera_and_ego_order(self):
        names = ["CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0"]
        frames = [{"cams": {cam: {"data_path": f"{cam}/{i}.jpg"} for cam in names}} for i in range(4)]
        self.assertEqual(frame_paths(frames), [f"{cam}/{i}.jpg" for cam in names for i in range(4)])
        statuses = [SimpleNamespace(ego_pose=[i, i, 0], driving_command=[1, 0, 0, 0],
                                    ego_velocity=[i, 2], ego_acceleration=[1, 2]) for i in range(4)]
        np.testing.assert_array_equal(state_vector(statuses),
                                      [1, 0, 0, 0, 3, 2, 1, 2, 0, 0, 0, 1, 1, 0, 2, 2, 0, 3, 3, 0])

    def test_partial_or_repeated_scenes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.npz"
            xy = np.zeros((2, 8, 2), dtype=np.float32)
            np.savez(path, tokens=["a", "b"], xy=xy)
            with self.assertRaises(ValueError):
                load_predictions(path)
            self.assertEqual(len(load_predictions(path, allow_subset=True)[0]), 2)
            np.savez(path, tokens=["a", "a"], xy=xy)
            with self.assertRaises(ValueError):
                load_predictions(path, allow_subset=True)

    def test_scoring_keeps_zero_and_partial_collision_credit(self):
        scores = pdms100([[1, 1, 1, 1, 1], [0.5, 1, 1, 1, 1], [1, 0, 1, 1, 1]])
        np.testing.assert_array_equal(scores, [100, 50, 0])
        self.assertEqual(scores.mean(), 50)
        poses = central_poses(np.column_stack((np.arange(1, 9), np.zeros(8))))
        np.testing.assert_array_equal(poses[:, 2], 0)


if __name__ == "__main__":
    unittest.main()
