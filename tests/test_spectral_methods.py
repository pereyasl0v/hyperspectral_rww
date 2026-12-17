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


class LocalContrastTests(unittest.TestCase):
    def test_explicit_symmetric_rings(self):
        from local_contrast import contrast_map

        cube = np.random.default_rng(42).integers(1, 200, (9, 10, 4), dtype=np.uint8)
        cube[2, 4] = 0
        for method in ("brightness", "l1", "shape", "mad", "madshape"):
            with self.subTest(method=method):
                result, info = contrast_map(cube, method, inner=3, outer=7)
                samples = cube.astype(float)
                if method in ("shape", "madshape"):
                    samples /= np.maximum(np.abs(samples).sum(axis=-1, keepdims=True), 1e-12)
                floor = np.maximum(1e-10, np.median(np.abs(np.diff(samples, axis=1)), axis=(0, 1)) / .95387255)
                padded = np.pad(samples, ((3, 3), (3, 3), (0, 0)), mode="symmetric")
                self.assertEqual(info["channels"], [1, 2, 3, 4])
                for y, x in [(0, 0), (8, 9), (2, 4), (5, 6)]:
                    bg = np.array([padded[y+i, x+j] for i in range(7) for j in range(7)
                                   if max(abs(i-3), abs(j-3)) > 1])
                    sample = samples[y, x]
                    if method == "brightness":
                        expected = abs(sample.mean() - bg.mean())
                    elif method in ("l1", "shape"):
                        expected = np.abs(sample - bg.mean(axis=0)).mean()
                    else:
                        m = np.median(bg, axis=0)
                        d = np.median(np.abs(bg - m), axis=0)
                        expected = np.minimum(8, np.abs(sample-m) / np.maximum(1.4826*d, floor)).mean()
                    self.assertAlmostEqual(result[y, x], expected, places=10)

    def test_constant_spectra_and_scale(self):
        from local_contrast import contrast_map

        cube = np.full((10, 10, 3), 7, dtype=np.uint16)
        for method in ("brightness", "l1", "shape", "mad", "madshape"):
            np.testing.assert_array_equal(contrast_map(cube, method)[0], 0)
        cube[5, 5] *= 3
        self.assertEqual(contrast_map(cube, "mad")[0][5, 5], 8)
        np.testing.assert_array_equal(contrast_map(cube, "madshape")[0], 0)
        for n in (1, 3):
            values, _ = contrast_map(np.zeros((4, n, 3)), "madshape")
            np.testing.assert_array_equal(values, 0)

    def test_robust_contrast_resists_single_background_outlier(self):
        from local_contrast import contrast_map

        clean = np.full((11, 11, 4), 100, dtype=np.uint16)
        clean[5, 5, :] = 120
        contaminated = clean.copy()
        contaminated[2, 2, :] = 1000

        lsc_clean, _ = contrast_map(clean, "l1", inner=3, outer=7, bands=0)
        lsc_contaminated, _ = contrast_map(contaminated, "l1", inner=3, outer=7, bands=0)
        rlsc_clean, _ = contrast_map(clean, "mad", inner=3, outer=7, bands=0)
        rlsc_contaminated, _ = contrast_map(contaminated, "mad", inner=3, outer=7, bands=0)

        # Единичный выброс сдвигает среднее фонового кольца, но не его медиану.
        self.assertNotAlmostEqual(float(lsc_clean[5, 5]), float(lsc_contaminated[5, 5]))
        self.assertAlmostEqual(float(rlsc_clean[5, 5]), float(rlsc_contaminated[5, 5]), places=10)
        self.assertEqual(float(rlsc_clean[5, 5]), 8.0)

    def test_parallel_contrast_matches_serial(self):
        from local_contrast import contrast_map

        cube = np.random.default_rng(2026).integers(1, 4096, (101, 107, 5), dtype=np.uint16)
        for method in ("brightness", "l1", "shape", "mad", "madshape"):
            with self.subTest(method=method):
                serial, _ = contrast_map(cube, method, inner=3, outer=11, bands=0,
                                         backend="cpu", workers=1)
                parallel, details = contrast_map(cube, method, inner=3, outer=11, bands=0,
                                                 backend="cpu", workers=3)
                np.testing.assert_allclose(parallel, serial, rtol=0, atol=1e-12)
                self.assertEqual(details["compute_backend"], "cpu")
                self.assertEqual(details["workers"], 3)

    def test_gpu_backend_is_optional_and_explicit(self):
        from compute_backend import cupy_module
        from local_contrast import contrast_map

        # Прямоугольная форма отдельно проверяет индексы интегрального изображения GPU.
        cube = np.random.default_rng(17).integers(1, 256, (19, 23, 3), dtype=np.uint16)
        methods = ("brightness", "l1", "shape", "mad", "madshape")
        if cupy_module() is None:
            with self.assertRaisesRegex(ValueError, "GPU недоступен"):
                contrast_map(cube, "mad", inner=3, outer=7, backend="gpu")
        else:
            for method in methods:
                with self.subTest(method=method):
                    cpu, _ = contrast_map(cube, method, inner=3, outer=7, bands=0,
                                          backend="cpu", workers=1)
                    gpu, details = contrast_map(cube, method, inner=3, outer=7, bands=0,
                                                backend="gpu")
                    np.testing.assert_allclose(gpu, cpu, rtol=1e-10, atol=1e-10)
                    self.assertEqual(details["compute_backend"], "gpu")

    def test_spectral_methods_parallel_match_serial(self):
        rng = np.random.default_rng(18)
        cube = rng.integers(1, 256, (9, 11, 4), dtype=np.uint8)
        sam_serial = spectral_angle_map(cube, inner=1, outer=5, workers=1)
        sam_parallel = spectral_angle_map(cube, inner=1, outer=5, workers=3)
        np.testing.assert_allclose(sam_parallel, sam_serial, rtol=0, atol=1e-12)
        mean = cube.mean(axis=(0, 1))
        covariance = np.cov(cube.reshape(-1, 4).T)
        rx_serial, _ = local_rx_map(cube, mean, covariance, inner=1, outer=5,
                                    components=0, workers=1)
        rx_parallel, details = local_rx_map(cube, mean, covariance, inner=1, outer=5,
                                            components=0, workers=2)
        np.testing.assert_allclose(rx_parallel, rx_serial, rtol=1e-10, atol=1e-10)
        self.assertEqual(details["workers"], 2)

    def test_channels_windows_and_tiling(self):
        from local_contrast import contrast_map

        cube = np.random.default_rng(8).random((98, 97, 13))
        values, params = contrast_map(cube, "mad")
        self.assertEqual(params["channels"], [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13])
        selected = cube[..., np.array(params["channels"]) - 1]
        np.testing.assert_array_equal(values, contrast_map(selected, "mad", bands=0)[0])
        self.assertEqual(len(contrast_map(cube, "l1", bands=0)[1]["channels"]), 13)
        for opts in (dict(inner=2), dict(outer=3), dict(bands=5)):
            with self.assertRaises(ValueError):
                contrast_map(cube, "mad", **opts)

    def test_queues(self):
        from local_contrast import contrast_map

        cube = np.random.default_rng(80).random((7, 8, 5))

        def order(name):
            return np.argsort(-contrast_map(cube, name)[0].ravel(), kind="stable")

        expected = list(dict.fromkeys(i for pair in zip(order("mad"), order("madshape")) for i in pair))
        np.testing.assert_array_equal(order("alternate"), expected)
        np.testing.assert_array_equal(order("raster"), np.arange(56))
        np.testing.assert_array_equal(order("random"), np.random.default_rng(20261212).permutation(56))
