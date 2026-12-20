"""Проверки чтения MATLAB MAT-файлов и ориентации гиперспектрального куба."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from scipy.io import savemat

from mat_reader import read_mat_cube


class MATReaderTests(unittest.TestCase):
    def test_scipy_mat_cube_and_ground_truth(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "scene.mat"
            cube = np.arange(6 * 8 * 4, dtype=np.uint16).reshape(6, 8, 4)
            labels = np.zeros((6, 8), dtype=np.uint8)
            labels[1:3, 4:6] = 1
            savemat(path, {"data": cube, "map": labels, "auxiliary": np.ones((6, 8))})

            result = read_mat_cube(path)
            np.testing.assert_array_equal(result.cube, cube)
            np.testing.assert_array_equal(result.ground_truth, labels)
            self.assertEqual(result.config.variable, "data")
            self.assertEqual(result.config.axis_order, "yxk")
            self.assertEqual(result.config.ground_truth_variable, "map")

    def test_default_yxk_and_explicit_channels_first_order(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "channels_first.mat"
            cube = np.arange(4 * 6 * 9, dtype=np.float32).reshape(4, 6, 9)
            savemat(path, {"cube": cube})

            default = read_mat_cube(path)
            np.testing.assert_array_equal(default.cube, cube)
            self.assertEqual(default.config.axis_order, "yxk")

            channels_first = read_mat_cube(path, axis_order="kyx")
            np.testing.assert_array_equal(channels_first.cube, cube.transpose(1, 2, 0))
            self.assertEqual(channels_first.config.axis_order, "kyx")

    def test_matlab_v73_hdf5_dimension_order(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "scene_v73.mat"
            cube = np.arange(6 * 8 * 4, dtype=np.uint16).reshape(6, 8, 4)
            labels = np.zeros((6, 8), dtype=np.uint8)
            labels[2:4, 1:3] = 1
            # MATLAB v7.3 массивы видны в HDF5 с обратным порядком размерностей.
            with h5py.File(path, "w") as handle:
                handle.create_dataset("data", data=cube.transpose(2, 1, 0))
                handle.create_dataset("map", data=labels.T)

            result = read_mat_cube(path)
            np.testing.assert_array_equal(result.cube, cube)
            np.testing.assert_array_equal(result.ground_truth, labels)

    def test_invalid_file_has_actionable_error(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "not_a_cube.mat"
            savemat(path, {"vector": np.arange(12), "image": np.ones((5, 6))})
            with self.assertRaisesRegex(ValueError, "трёхмерный"):
                read_mat_cube(path)


if __name__ == "__main__":
    unittest.main()
