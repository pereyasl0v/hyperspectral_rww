"""Проверка формирования и проверки пакета передачи на Землю."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from downlink import PACKET_FILES, build_downlink_package, candidate_spectrum, extract_downlink_archive


class DownlinkPackageTests(unittest.TestCase):
    def test_package_contains_only_masked_pixel_spectra_and_local_background(self):
        rng = np.random.default_rng(42)
        cube = rng.integers(1, 200, (12, 16, 5), dtype=np.uint16)
        mask = np.zeros((12, 16), dtype=bool)
        mask[2:4, 3:6] = True
        mask[8, 12] = True
        score = np.arange(12 * 16, dtype=np.float32).reshape(12, 16)
        quicklook = np.zeros((12, 16, 3), dtype=np.uint8)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.fromarray(quicklook).save(root / "quicklook.png")
            result = build_downlink_package(
                cube, mask, root / "quicklook.png", root / "downlink",
                metadata={"method": "mad", "label": "RLSC · MAD"}, score_map=score,
                context_margin=3, source_file_bytes=100_000,
            )
            archive_data = (root / "downlink.zip").read_bytes()
            with ZipFile(BytesIO(archive_data)) as archive:
                self.assertEqual(set(archive.namelist()), PACKET_FILES)
                manifest = __import__("json").loads(archive.read("manifest.json"))
                self.assertEqual(manifest["scene"]["height"], 12)
                self.assertEqual(manifest["mask"]["pixels"], int(mask.sum()))
                self.assertNotIn("cube.npy", archive.namelist())
                with np.load(BytesIO(archive.read("spectra.npz")), allow_pickle=False) as spectra:
                    np.testing.assert_array_equal(spectra["coordinates_yx"], np.argwhere(mask))
                    np.testing.assert_array_equal(spectra["pixel_spectra"], cube[mask])
                    self.assertEqual(spectra["object_mean_spectra"].shape, (2, 5))
                    self.assertEqual(spectra["background_mean_spectra"].shape, (2, 5))
                    self.assertTrue(np.all(spectra["background_pixel_counts"] > 0))
            self.assertEqual(result["candidate_count"], 2)
            self.assertEqual(result["spectral_samples"], int(mask.sum()))
            imported = extract_downlink_archive(archive_data, root / "ground")
            self.assertEqual(len(imported["candidates"]), 2)
            selected = candidate_spectrum(root / "ground", 1)
            self.assertEqual(len(selected["wavelengths_nm"]), 5)
            self.assertEqual(len(selected["object_mean_spectrum"]), 5)
            self.assertGreater(selected["background_pixel_count"], 0)

    def test_large_scene_round_trip(self):
        shape = (2001, 2000)
        cube = np.zeros((*shape, 2), dtype=np.uint8)
        mask = np.zeros(shape, dtype=bool)
        mask[-2:, -2:] = True
        cube[mask] = [11, 22]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (shape[1], shape[0])).save(root / "rgb.png")
            result = build_downlink_package(cube, mask, root / "rgb.png", root / "downlink",
                                            context_margin=0)
            self.assertEqual(result["mask_pixels"], 4)
            self.assertEqual(result["candidate_count"], 1)
            received = extract_downlink_archive((root / "downlink.zip").read_bytes(),
                                                root / "ground")
            scene = received["manifest"]["scene"]
            self.assertEqual((scene["height"], scene["width"]), shape)
            with np.load(root / "ground" / "spectra.npz", allow_pickle=False) as spectra:
                np.testing.assert_array_equal(spectra["coordinates_yx"], np.argwhere(mask))
                np.testing.assert_array_equal(spectra["pixel_spectra"], cube[mask])

    def test_component_connectivity_is_respected(self):
        cube = np.arange(25, dtype=np.uint8).reshape(5, 5, 1).repeat(2, axis=2)
        mask = np.eye(5, dtype=bool)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.fromarray(np.zeros((5, 5, 3), dtype=np.uint8)).save(root / "rgb.png")
            four = build_downlink_package(cube, mask, root / "rgb.png", root / "four",
                                          context_margin=0, connectivity=4)
            eight = build_downlink_package(cube, mask, root / "rgb.png", root / "eight",
                                           context_margin=0, connectivity=8)
            self.assertEqual(four["candidate_count"], 5)
            self.assertEqual(eight["candidate_count"], 1)

    def test_empty_mask_is_a_valid_packet(self):
        cube = np.ones((4, 5, 2), dtype=np.uint8)
        mask = np.zeros((4, 5), dtype=bool)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8)).save(root / "rgb.png")
            result = build_downlink_package(cube, mask, root / "rgb.png", root / "downlink", context_margin=0)
            self.assertEqual(result["candidate_count"], 0)
            payload = extract_downlink_archive((root / "downlink.zip").read_bytes(), root / "ground")
            self.assertEqual(payload["candidates"], [])

    def test_rejects_non_packet_zip_and_path_traversal(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = BytesIO()
            with ZipFile(data, "w", ZIP_DEFLATED) as archive:
                archive.writestr("../manifest.json", "{}")
            with self.assertRaises(ValueError):
                extract_downlink_archive(data.getvalue(), root / "bad")
