"""Сопоставление карт с независимым прямым расчётом, включая границы."""

import unittest
import numpy as np

from spectral_methods import local_rx_map, spectral_angle_map
from mahalanobis.anomaly_mask import create_anomaly_mask


def background(cube, x, y, inner, outer):
    yy, xx = np.indices(cube.shape[:2])
    radius = np.maximum(abs(xx - x), abs(yy - y))
    return cube[(radius <= outer // 2) & (radius > inner // 2)].astype(float)


class SpectralMethodsTests(unittest.TestCase):
    def test_sam_known_angles_scaling_and_undefined_spectra(self):
        cube = np.array([[[1, 0], [0, 1], [1, 1], [2, 0], [0, 0]]], dtype=np.uint16)
        result = spectral_angle_map(cube, "pixel", pixel=(0, 0))
        np.testing.assert_allclose(result[0, :4], [0, np.pi / 2, np.pi / 4, 0], atol=1e-7)
        self.assertTrue(np.isnan(result[0, 4]))
        mask = create_anomaly_mask(result, 50)
        self.assertFalse(mask[0, 4])
        self.assertTrue(mask[0, 1])
        with self.assertRaisesRegex(ValueError, "нулевой"):
            spectral_angle_map(cube, "pixel", pixel=(4, 0))

    def test_sam_local_matches_direct_ring_and_excludes_center(self):
        rng = np.random.default_rng(42)
        cube = rng.integers(1, 4096, (7, 9, 4), dtype=np.uint16)
        actual = spectral_angle_map(cube, "local", inner=1, outer=5)
        expected = np.empty(cube.shape[:2])
        for y, x in np.ndindex(expected.shape):
            target = background(cube, x, y, 1, 5).mean(axis=0)
            sample = cube[y, x].astype(float)
            expected[y, x] = np.arccos(np.clip(sample @ target / np.linalg.norm(sample) / np.linalg.norm(target), -1, 1))
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_local_rx_matches_direct_regularized_covariance(self):
        rng = np.random.default_rng(12)
        cube = rng.integers(0, 256, (8, 9, 4), dtype=np.uint8)
        mean = cube.mean(axis=(0, 1))
        cov = np.cov(cube.reshape(-1, 4).T)
        actual, details = local_rx_map(cube, mean, cov, inner=1, outer=5, components=0)
        floor = np.linalg.eigvalsh(cov).clip(0).mean() * 1e-8
        expected = np.empty(cube.shape[:2])
        for y, x in np.ndindex(expected.shape):
            bg = background(cube, x, y, 1, 5)
            covariance = np.cov(bg.T)
            regularized = .99 * covariance + (.01 * max(np.trace(covariance) / 4, floor) + floor) * np.eye(4)
            delta = cube[y, x] - bg.mean(axis=0)
            expected[y, x] = delta @ np.linalg.solve(regularized, delta)
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        self.assertFalse(details["pca"])

    def test_rx_pca_and_constant_singular_background(self):
        rng = np.random.default_rng(9)
        cube = rng.normal(size=(6, 8, 12))
        mean = cube.mean(axis=(0, 1))
        covariance = np.cov(cube.reshape(-1, 12).T)
        result, details = local_rx_map(cube, mean, covariance, inner=1, outer=5, components=8)
        _, vectors = np.linalg.eigh(covariance)
        reduced = (cube - mean) @ vectors[:, -8:]
        reduced_cov = np.cov(reduced.reshape(-1, 8).T)
        reference, _ = local_rx_map(reduced, reduced.mean(axis=(0, 1)), reduced_cov,
                                    inner=1, outer=5, components=0)
        np.testing.assert_allclose(result, reference, rtol=1e-10)
        self.assertTrue(details["pca"])
        constant = np.full((5, 5, 3), 4095, dtype=np.uint16)
        result, _ = local_rx_map(constant, np.full(3, 4095), np.zeros((3, 3)), inner=1, outer=3)
        np.testing.assert_array_equal(result, 0)

    def test_invalid_windows_and_reference(self):
        cube = np.ones((3, 3, 2))
        for inner, outer in ((2, 5), (5, 5), (1, 103)):
            with self.subTest(inner=inner, outer=outer), self.assertRaises(ValueError):
                spectral_angle_map(cube, inner=inner, outer=outer)
        with self.assertRaises(ValueError):
            spectral_angle_map(cube, "pixel", pixel=(3, 1))
        with self.assertRaisesRegex(ValueError, "двух пикселей"):
            spectral_angle_map(cube, inner=5, outer=7)

    def test_ring_tiles_are_consistent_at_seams(self):
        cube = np.random.default_rng(42).integers(1, 256, (132, 260, 2), dtype=np.uint8)
        mean = cube.mean(axis=(0, 1))
        covariance = np.cov(cube.reshape(-1, 2).T)
        sam = spectral_angle_map(cube, inner=1, outer=5)
        rx, _ = local_rx_map(cube, mean, covariance, inner=1, outer=5, components=0)
        floor = np.trace(covariance) / 2 * 1e-8
        for y, x in ((0, 0), (127, 127), (128, 128), (128, 255), (131, 259)):
            bg = background(cube, x, y, 1, 5)
            target = bg.mean(axis=0)
            sample = cube[y, x].astype(float)
            expected_sam = np.arccos(np.clip(sample @ target / np.linalg.norm(sample) / np.linalg.norm(target), -1, 1))
            cov = np.cov(bg.T)
            regularized = .99 * cov + (.01 * max(np.trace(cov) / 2, floor) + floor) * np.eye(2)
            delta = sample - target
            self.assertAlmostEqual(sam[y, x], expected_sam, places=10)
            self.assertAlmostEqual(rx[y, x], delta @ np.linalg.solve(regularized, delta), places=8)
