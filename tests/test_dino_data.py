"""Check the DINO input layout without installing NAVSIM or opening sensor data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from vjepa_navsim.dino_prepare import calibration, from_extracted, groups, metadata


class DinoInputTests(unittest.TestCase):
    def test_current_camera_geometry(self):
        cameras = {}
        for i, name in enumerate(("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")):
            cameras[name] = {
                "cam_intrinsic": np.eye(3) * (i + 1),
                "sensor2lidar_rotation": np.eye(3),
                "sensor2lidar_translation": np.array([i, 1, 2]),
                "distortion": np.arange(5),
            }
        frame = {"cams": dict(reversed(list(cameras.items()))), "lidar2ego": np.eye(4)}
        cal = calibration(frame)
        self.assertEqual(cal.shape, (4, 26))
        self.assertEqual(cal.dtype, np.float64)
        np.testing.assert_array_equal(cal[:, 0], [1, 2, 3, 4])
        np.testing.assert_array_equal(cal[:, 18], [0, 1, 2, 3])
        np.testing.assert_array_equal(cal[0, 21:], np.arange(5))
        frame["lidar2ego"][0, 3] = 1
        with self.assertRaises(ValueError):
            calibration(frame)

    def test_join_tokens_and_preserve_precision(self):
        with TemporaryDirectory() as folder:
            ego = Path(folder) / "ego.npz"
            rig = Path(folder) / "rig.npz"
            output = Path(folder) / "inputs.npz"
            states = np.arange(40).reshape(2, 20)
            cal = np.arange(208).reshape(2, 4, 26) / 7.0
            np.savez(ego, tokens=["ff", "01"], ego=states)
            np.savez(rig, tokens=["01", "ff"], rig=np.array([1, 0], dtype=np.int32),
                     camera=["CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0"], cal=cal)
            joined = from_extracted(ego, rig)
            np.savez(output, **joined)
            tokens, values, paths, indices, table = metadata(output)
            self.assertEqual(tokens.tolist(), ["01", "ff"])
            np.testing.assert_array_equal(values, states[::-1])
            self.assertEqual(values.dtype, np.float32)
            self.assertIsNone(paths)
            self.assertEqual(indices.dtype, np.int64)
            np.testing.assert_array_equal(table[indices], cal[::-1])
            joined["rig"][0] = -1
            np.savez(output, **joined)
            with self.assertRaises(ValueError):
                metadata(output)

    def test_reference_batch_order_and_tail(self):
        batches = groups(12146)
        self.assertEqual(len(batches), 12146)
        np.testing.assert_array_equal(batches[0], [0])
        self.assertEqual([len(x) for x in groups(9, batch_size=4)], [4, 4, 1])
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(12146))
        self.assertEqual([len(x) for x in groups(2)], [1, 1])
        with self.assertRaises(ValueError):
            groups(2, batch_size=0)


if __name__ == "__main__":
    unittest.main()
