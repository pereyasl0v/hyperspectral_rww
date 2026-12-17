"""Численные проверки укрупнения (параметры только синтетические)."""

import unittest

import numpy as np

from spatial_resampling import resample_cube, spatial_plan


class SpatialResamplingTests(unittest.TestCase):
    def test_integer_anisotropic_blocks_and_crop(self):
        cube = np.arange(7 * 5 * 3, dtype=np.uint16).reshape(7, 5, 3)
        original = cube.copy()
        result, plan = resample_cube(cube, 1000, 0.76, 3, 0.76)
        expected = np.array([[cube[y:y+3, x:x+2].mean(axis=(0, 1))
                              for x in (0, 2)] for y in (0, 3)])
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(cube, original)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (2, 2, 3))
        self.assertEqual(plan["factors"], {"x": 2, "y": 3})
        self.assertEqual(plan["cropped_source_pixels"], {"x": 1, "y": 1})
        self.assertAlmostEqual(plan["retained_fraction"], 24 / 35)

    def test_fractional_two_axes_against_direct_overlap(self):
        cube = np.random.default_rng(42).integers(0, 4096, (5, 7, 11), dtype=np.uint16)
        target = 0.57
        result, plan = resample_cube(cube, 1000, 0.57, 2.5, target)
        self.assertEqual(result.shape, (2, 4, 11))
        bx, by = 1.5, 2.5
        expected = np.zeros(result.shape)
        for j in range(result.shape[0]):
            for i in range(result.shape[1]):
                for y in range(cube.shape[0]):
                    wy = max(0, min((j+1)*by, y+1) - max(j*by, y))
                    for x in range(cube.shape[1]):
                        wx = max(0, min((i+1)*bx, x+1) - max(i*bx, x))
                        expected[j, i] += cube[y, x] * wx * wy / (bx * by)
        np.testing.assert_allclose(result, expected, rtol=1e-7)
        self.assertAlmostEqual(plan["cropped_source_pixels"]["x"], 1)
        self.assertAlmostEqual(plan["cropped_source_pixels"]["y"], 0)

    def test_fractional_value_and_identity(self):
        cube = np.array([[[0, 100], [3, 103], [6, 106]]], dtype=np.uint8)
        result, _ = resample_cube(cube, 1000, 0.57, 1, 0.57)
        np.testing.assert_allclose(result, [[[1, 101], [5, 105]]])
        result, _ = resample_cube(cube, 1000, 0.38, 1, 0.38)
        np.testing.assert_array_equal(result, cube)
        self.assertFalse(np.shares_memory(result, cube))
        result, _ = resample_cube(np.array([[[0, 1], [1, 2]]]), 1000, 0.76, 1, 0.76)
        np.testing.assert_array_equal(result, [[[0.5, 1.5]]])

    def test_constant_and_single_complete_pixel(self):
        cube = np.full((3, 3, 2), 4095, dtype=np.uint16)
        result, plan = resample_cube(cube, 1000, 0.38, 1, 0.95)
        np.testing.assert_array_equal(result, [[[4095, 4095]]])
        self.assertAlmostEqual(plan["cropped_m"]["x"], 0.19)
        self.assertAlmostEqual(plan["cropped_m"]["y"], 0.19)

    def test_invalid_parameters(self):
        for args in ((0, 1, 1, 1), (1000, -1, 1, 1), (1000, 1, 0, 1),
                     (1000, 1, 1, float("nan")), (1000, 1, 1, float("inf")),
                     (1000, 1, 1, 0.5), (1000, 0.1, 1, 0.2), (1000, 1, 1, 100)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                spatial_plan((4, 4, 2), *args)


if __name__ == "__main__":
    unittest.main()
