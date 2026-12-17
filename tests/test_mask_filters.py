"""Геометрия областей, замыкание и сохранение исходной маски."""

import unittest
import numpy as np

from mask_filters import MaskFilterConfig, binary_closing, filter_mask


class MaskFilterTests(unittest.TestCase):
    def test_disabled_filters_preserve_mask_and_input(self):
        mask = np.random.default_rng(7).random((20, 30)) > .8
        original = mask.copy()
        filtered, summary, _ = filter_mask(mask)
        np.testing.assert_array_equal(filtered, original)
        np.testing.assert_array_equal(mask, original)
        self.assertEqual(summary["raw_pixels"], summary["pixels"])

    def test_area_rejects_small_and_large_regions_inclusively(self):
        mask = np.zeros((20, 35), bool)
        mask[1, 1] = True
        mask[3:6, 3:6] = True
        mask[3:11, 12:20] = True
        filtered, summary, regions = filter_mask(mask, MaskFilterConfig(geometry=True, min_area=9, max_area=9))
        self.assertEqual(summary["components_before"], 3)
        self.assertEqual(summary["components_after"], 1)
        self.assertEqual(filtered.sum(), 9)
        self.assertTrue(filtered[3:6, 3:6].all())
        self.assertEqual(sorted(regions["area"].tolist()), [1, 9, 64])

    def test_length_elongation_and_extent(self):
        mask = np.zeros((30, 40), bool)
        mask[1, 1:10] = True
        mask[5:8, 2:5] = True
        mask[15, 20:25] = True
        mask[15:20, 20] = True
        filtered, _, _ = filter_mask(mask, MaskFilterConfig(geometry=True, max_length=5))
        self.assertFalse(filtered[1].any())
        self.assertTrue(filtered[5:8, 2:5].all())
        filtered, _, regions = filter_mask(mask, MaskFilterConfig(geometry=True, max_elongation=4, min_extent=.5))
        self.assertEqual(filtered.sum(), 9)
        self.assertAlmostEqual(regions["elongation"][0], 9)
        self.assertAlmostEqual(regions["extent"][2], 9/25)

    def test_diagonal_connectivity_and_rotated_line(self):
        mask = np.eye(9, dtype=bool)
        four, summary, _ = filter_mask(mask, MaskFilterConfig(geometry=True, min_area=2, connectivity=4))
        self.assertFalse(four.any())
        self.assertEqual(summary["components_before"], 9)
        eight, summary, _ = filter_mask(mask, MaskFilterConfig(geometry=True, min_area=2, connectivity=8))
        np.testing.assert_array_equal(eight, mask)
        self.assertEqual(summary["components_before"], 1)
        elongated, _, _ = filter_mask(mask, MaskFilterConfig(geometry=True, max_elongation=4))
        self.assertFalse(elongated.any())

    def test_closing_joins_gap_before_size_filter(self):
        mask = np.zeros((9, 13), bool)
        mask[3:6, 2:5] = True
        mask[3:6, 6:9] = True
        before, _, _ = filter_mask(mask, MaskFilterConfig(geometry=True, max_area=15))
        self.assertEqual(before.sum(), 18)
        after, summary, _ = filter_mask(mask, MaskFilterConfig(closing_radius=1, geometry=True, max_area=15))
        self.assertEqual(summary["closed_pixels"], 21)
        self.assertEqual(summary["components_before"], 1)
        self.assertFalse(after.any())

    def test_closing_matches_direct_infinite_zero_extension_and_preserves_edges(self):
        mask = np.random.default_rng(2).random((7, 11)) > .7
        mask[0, :3] = True
        for radius in (1, 2):
            padded = np.pad(mask, 2 * radius)
            dilated = np.zeros_like(padded)
            for y, x in np.ndindex(padded.shape):
                dilated[y, x] = padded[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1].any()
            eroded = np.zeros_like(padded)
            for y in range(radius, padded.shape[0] - radius):
                for x in range(radius, padded.shape[1] - radius):
                    eroded[y, x] = dilated[y-radius:y+radius+1, x-radius:x+radius+1].all()
            expected = eroded[2*radius:-2*radius, 2*radius:-2*radius]
            np.testing.assert_array_equal(binary_closing(mask, radius), expected)
            self.assertTrue(binary_closing(mask, radius)[0, :3].all())

    def test_invalid_spectra_empty_mask_and_validation(self):
        mask = np.ones((5, 5), bool)
        valid = mask.copy()
        valid[2, 2] = False
        result, _, _ = filter_mask(mask, MaskFilterConfig(closing_radius=1), valid=valid)
        self.assertFalse(result[2, 2])
        result, summary, regions = filter_mask(np.zeros((5, 5), bool))
        self.assertEqual(summary["components_after"], 0)
        self.assertEqual(len(regions["id"]), 0)
        for settings in ({"closing_radius":13}, {"min_area":10,"max_area":5}, {"max_elongation":.5},
                         {"min_extent":1.1}, {"max_elongation":float("nan")}, {"connectivity":6}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                MaskFilterConfig(**settings)

    def test_large_mask_and_filter_bounds(self):
        from mask_filters import label_mask_components

        mask = np.zeros((2001, 2000), dtype=bool)
        mask[-2:, -2:] = True
        labels = label_mask_components(mask)
        np.testing.assert_array_equal(labels > 0, mask)
        config = MaskFilterConfig(geometry=True, max_area=5_000_000, max_length=70_000)
        filtered, summary, _ = filter_mask(mask, config)
        np.testing.assert_array_equal(filtered, mask)
        self.assertEqual(summary["components_after"], 1)
        self.assertEqual(summary["pixels"], 4)
        config = MaskFilterConfig(geometry=True, min_area=4_000_001)
        filtered, _, _ = filter_mask(mask, config)
        self.assertFalse(filtered.any())

    def test_label_mask_components_respects_connectivity(self):
        from mask_filters import label_mask_components

        mask = np.eye(4, dtype=bool)
        four = label_mask_components(mask, connectivity=4)
        eight = label_mask_components(mask, connectivity=8)
        self.assertEqual(len(np.unique(four[four > 0])), 4)
        self.assertEqual(len(np.unique(eight[eight > 0])), 1)
        np.testing.assert_array_equal(four > 0, mask)
        np.testing.assert_array_equal(eight > 0, mask)
