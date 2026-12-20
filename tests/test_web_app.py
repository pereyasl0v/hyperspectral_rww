"""Проверка загрузки RWW и численных результатов через HTTP."""

from functools import partial
from http.server import ThreadingHTTPServer
import io
import json
from struct import pack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from web_app import Handler
from local_contrast import CONTRASTS, CONTROLS, METHODS, contrast_map


class WebAnalysisTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, root=self.root))
        self.addCleanup(server.server_close)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def request(self, path, body=None):
        req = Request(self.url + path, data=body, headers={"X-RWW-Client": "web"})
        with urlopen(req, timeout=30) as response:
            return response.read()

    def test_favicon(self):
        from xml.etree import ElementTree

        with urlopen(self.url + "/favicon.svg", timeout=30) as response:
            self.assertEqual(response.headers.get_content_type(), "image/svg+xml")
            self.assertEqual(ElementTree.fromstring(response.read()).tag,
                             "{http://www.w3.org/2000/svg}svg")
        self.assertIn(b'href="/favicon.svg"', self.request("/"))

    def test_validate_accepts_rww_larger_than_256_mib(self):
        x, y, k = 1024, 2304, 128
        size = x * y * k
        self.assertGreater(size, 256 * 1024**2)
        query = f"x={x}&k={k}&header=0"
        result = json.loads(self.request(f"/validate?{query}&size={size}"))
        self.assertTrue(result["ok"])
        self.assertEqual((result["x"], result["y"], result["k"]), (x, y, k))
        for invalid_size in (-1, size + 1):
            with self.subTest(size=invalid_size), self.assertRaises(HTTPError) as error:
                self.request(f"/validate?{query}&size={invalid_size}")
            self.assertEqual(error.exception.code, 400)

    def test_validate_accepts_user_rww_and_unbounded_geometry(self):
        # Заголовок и длина реального RAW8 из отчёта пользователя.
        prefix = "00040000410600006500000000b8020024000000000000008000000070050000"
        result = json.loads(self.request(
            "/validate?geometry=auto&view=reference&size=770255872&prefix=" + prefix))
        self.assertTrue(result["ok"])
        self.assertEqual((result["x"], result["y"], result["k"]), (1392, 4323, 128))
        self.assertEqual(result["x"] * result["y"], 6_017_616)

        # Каждая из следующих геометрий превышает один из прежних потолков.
        for x, y, k in ((2, 70000, 2), (17000, 2, 2), (2, 2, 513)):
            with self.subTest(x=x, y=y, k=k):
                prefix = pack("<8I", 1024, 0, 0, x * k, 0, 0, k, x)
                size = 1024 + x * y * k
                result = json.loads(self.request(
                    f"/validate?geometry=auto&size={size}&prefix={prefix.hex()}"))
                self.assertEqual((result["x"], result["y"], result["k"]), (x, y, k))

    def test_large_upload_reaches_processing(self):
        # Проверяем маршрутизацию по Content-Length без выделения сотен МиБ.
        size = 300 * 1024**2

        def process_upload(handler, url, declared_size):
            handler.json(200, {"path": url.path, "size": declared_size})

        with patch.object(Handler, "process_upload", new=process_upload):
            for path in ("/analyze", "/spatial"):
                with self.subTest(path=path):
                    req = Request(self.url + path, data=b"", headers={
                        "X-RWW-Client": "web", "Content-Length": str(size),
                    })
                    with urlopen(req, timeout=30) as response:
                        self.assertEqual(json.load(response), {"path": path, "size": size})

    def test_packed12_upload_and_window(self):
        # 0xABC, 0x123, 0x000, 0xFFF. Первые два отсчёта — канал 1.
        prefix = pack("<8I", 1024, 0, 0, 6, 0, 0, 2, 2)
        raw = prefix.ljust(1024, b"\0") + bytes.fromhex("AB 12 3C 00 FF F0")
        query = "geometry=auto&view=channel&number=1&black=0&white=4095"
        validation = json.loads(self.request(
            f"/validate?{query}&size={len(raw)}&prefix={prefix.hex()}"))
        self.assertTrue(validation["ok"])
        self.assertIn("compute", validation)
        self.assertIn("cpu_workers", validation["compute"])
        result = json.loads(self.request("/analyze?" + query, raw))
        self.assertEqual(result["encoding"], "RAW12")
        self.assertEqual((result["x"], result["y"], result["k"]), (2, 1, 2))
        np.testing.assert_array_equal(result["spectrum"], [(0xABC + 0x123) / 2, 4095 / 2])
        with Image.open(io.BytesIO(self.request(result["base"] + "visualization/preview.png"))) as image:
            np.testing.assert_array_equal(np.asarray(image), [[171, 18]])
        with self.assertRaises(HTTPError) as truncated:
            self.request("/analyze?" + query, raw[:-1])
        self.assertEqual(truncated.exception.code, 400)
        self.assertNotIn("По длине подходит", json.load(truncated.exception)["error"])

    def test_analysis_and_export(self):
        rng = np.random.default_rng(23)
        cube = rng.integers(0, 256, size=(5, 7, 4), dtype=np.uint8)
        raw = b"RWW!" + cube.transpose(0, 2, 1).tobytes()
        result = json.loads(self.request("/analyze?x=7&k=4&header=4&anomaly=80", raw))
        self.assertEqual((result["y"], result["x"], result["k"]), cube.shape)
        samples = cube.reshape(-1, 4)
        spectrum = samples.mean(axis=0)
        np.testing.assert_allclose(result["spectrum"], spectrum)
        covariance = np.cov(samples.T)
        centered = samples - spectrum
        expected = np.sum((centered @ np.linalg.pinv(covariance)) * centered, axis=1).reshape(5, 7)
        mask = expected > np.percentile(expected, 80)
        self.assertEqual(result["count"], int(mask.sum()))
        with Image.open(io.BytesIO(self.request(result["base"] + result["layers"]["mask_layer"]))) as image:
            self.assertEqual(image.mode, "RGBA")
            layer = np.asarray(image)
            np.testing.assert_array_equal(layer[:, :, 3], mask.astype(np.uint8) * 217)
            base = Image.new("RGBA", image.size, (7, 61, 113, 255))
            composed = np.asarray(Image.alpha_composite(base, image))
            np.testing.assert_array_equal(composed[~mask], np.asarray(base)[~mask])
            self.assertTrue(np.all(composed[mask, 0] > 7))
        with ZipFile(io.BytesIO(self.request(result["base"] + "archive.zip"))) as bundle:
            def array(filename):
                return np.load(io.BytesIO(bundle.read("mahalanobis/" + filename + ".npy")))
            np.testing.assert_allclose(array("mean_spectrum"), spectrum)
            np.testing.assert_allclose(array("covariance_matrix"), covariance)
            np.testing.assert_allclose(array("distance_map"), expected)
            np.testing.assert_array_equal(array("anomaly_mask"), mask)
            for name in bundle.namelist():
                if name.endswith(".png"):
                    png = self.request(result["base"] + name)
                    self.assertEqual(png, bundle.read(name))
                    with Image.open(io.BytesIO(png)) as image:
                        self.assertEqual(image.size, (7, 5))

    def test_page_and_removed_demo(self):
        for path in ("/", "/app.css", "/app.js", "/preview.js", "/viewport.js",
                     "/ground-viewer", "/ground-viewer.css", "/ground-viewer.js"):
            self.assertTrue(self.request(path))
        for path, body in (("/demo.rww", None), ("/demo", b"")):
            with self.assertRaises(HTTPError) as removed:
                self.request(path, body)
            self.assertEqual(removed.exception.code, 404)

    def test_sam_export_reference_units_and_masks(self):
        cube = np.array([[[1, 0], [0, 1], [1, 1], [2, 0], [0, 0]]], dtype=np.uint8)
        raw = cube.transpose(0, 2, 1).tobytes()
        result = json.loads(self.request("/analyze?x=5&k=2&header=0&method=sam&reference=pixel&pixel_x=0&pixel_y=0&anomaly=50", raw))
        self.assertEqual(result["method"], "sam")
        self.assertEqual(result["parameters"]["unit"], "rad")
        self.assertEqual(result["parameters"]["invalid_pixels"], 1)
        with ZipFile(io.BytesIO(self.request(result["base"] + "archive.zip"))) as bundle:
            values = np.load(io.BytesIO(bundle.read("sam/distance_map.npy")))
            np.testing.assert_allclose(values[0, :4], [0, np.pi/2, np.pi/4, 0], atol=1e-7)
            np.testing.assert_array_equal(np.load(io.BytesIO(bundle.read("sam/reference_spectrum.npy"))), [1, 0])
            parameters = json.loads(bundle.read("sam/parameters.json"))
            self.assertEqual(parameters["pixel"], [0, 0])
        for layer in result["layers"].values():
            with Image.open(io.BytesIO(self.request(result["base"] + layer))) as image:
                self.assertEqual(image.size, (5, 1))

    def test_local_methods_http(self):
        cube = np.random.default_rng(7).integers(1, 256, (7, 8, 4), dtype=np.uint8)
        for method in ("local_rx", "sam", *CONTRASTS):
            result = json.loads(self.request(f"/analyze?x=8&k=4&header=0&method={method}&inner=1&outer=5", cube.transpose(0, 2, 1).tobytes()))
            self.assertEqual(result["method"], method)
            self.assertEqual(result["parameters"]["outer"], 5)
            with ZipFile(io.BytesIO(self.request(result["base"] + "archive.zip"))) as bundle:
                values = np.load(io.BytesIO(bundle.read(method + "/distance_map.npy")))
                self.assertTrue(np.isfinite(values).all())
                self.assertEqual(values.shape, (7, 8))
            for layer in result["layers"].values():
                self.request(result["base"] + layer)
            if method in CONTRASTS:
                self.assertEqual(result["parameters"]["channels"], [1, 2, 3, 4])
                self.assertEqual(result["parameters"]["compute_backend"], "cpu")
                self.assertGreaterEqual(result["parameters"]["workers"], 1)
                self.assertGreaterEqual(result["parameters"]["algorithm_seconds"], 0)
                np.testing.assert_allclose(values, contrast_map(cube, method, inner=1, outer=5)[0])
        for query in ("method=mad&outer=4", "method=madshape&bands=7", "method=mad&backend=unknown", "method=unknown", "method=local_rx&outer=4", "method=local_rx&inner=9&outer=5",
                      "method=sam&reference=pixel", "method=sam&reference=pixel&pixel_x=8&pixel_y=0",
                      "method=sam&reference=wrong", "method=local_rx&components=7"):
            with self.subTest(query=query), self.assertRaises(HTTPError) as invalid:
                self.request("/analyze?x=8&k=4&header=0&" + query, cube.transpose(0, 2, 1).tobytes())
            self.assertEqual(invalid.exception.code, 400)

    def test_profile_hint_and_retry(self):
        # Один кадр младшего профиля не образует полного кадра старшего.
        size = 1024 + 696 * 64
        query = "x=1392&k=128&header=1024"
        with self.assertRaises(HTTPError) as invalid:
            self.request(f"/validate?{query}&size={size}")
        self.assertEqual(invalid.exception.code, 400)
        message = json.load(invalid.exception)["error"]
        for detail in ("45568", "1024", "44544", "178176", "696 × 64"):
            self.assertIn(detail, message)
        query = "x=696&k=64&header=1024"
        self.assertTrue(json.loads(self.request(f"/validate?{query}&size={size}"))["ok"])
        result = json.loads(self.request("/analyze?" + query, bytes(size)))
        self.assertEqual((result["x"], result["y"], result["k"]), (696, 1, 64))

    def test_mask_filters_export_and_reset_without_reanalysis(self):
        cube = np.zeros((20, 40, 2), dtype=np.uint8)
        cube[:, :, 0] = 100
        points = np.zeros((20, 40), bool)
        points[1, 1] = True
        points[3:6, 3:6] = True
        points[3:11, 12:20] = True
        cube[points] = [0, 100]
        result = json.loads(self.request("/analyze?x=40&k=2&header=0&method=sam&reference=pixel&pixel_x=0&pixel_y=0&anomaly=80", cube.transpose(0, 2, 1).tobytes()))
        original_png = self.request(result["base"] + result["layers"]["mask"])
        old_zip = self.request(result["base"] + "archive.zip")
        key = result["base"].split("/")[2]
        query = f"/filter-mask?result={key}"
        with patch("web_app.analyze_rww", side_effect=AssertionError("Повторный спектральный расчёт")):
            filtered = json.loads(self.request(query + "&geometry=1&min_area=5&max_area=20", b""))
            self.assertEqual(filtered["summary"]["raw_pixels"], 74)
            self.assertEqual(filtered["summary"]["pixels"], 9)
            self.assertEqual(filtered["summary"]["components_before"], 3)
            self.assertEqual(filtered["summary"]["components_after"], 1)
            self.request(result["base"] + filtered["image"])
            for name, count in (("overlay", 9), ("raw_overlay", 74)):
                with Image.open(io.BytesIO(self.request(result["base"] + filtered[name]))) as image:
                    self.assertEqual(image.mode, "RGBA")
                    self.assertEqual(int((np.asarray(image)[:, :, 3] > 0).sum()), count)
            new_zip = self.request(result["base"] + "archive.zip")
            self.assertNotEqual(old_zip, new_zip)
            with ZipFile(io.BytesIO(new_zip)) as bundle:
                raw = np.load(io.BytesIO(bundle.read("sam/anomaly_mask.npy")))
                processed = np.load(io.BytesIO(bundle.read("filtered/anomaly_mask.npy")))
                np.testing.assert_array_equal(raw, points)
                self.assertEqual(processed.sum(), 9)
                settings = json.loads(bundle.read("filtered/parameters.json"))
                self.assertEqual(settings["filters"]["max_area"], 20)
                self.assertEqual(settings["calculation"]["method"], "sam")
                self.assertEqual(len(bundle.read("filtered/components.csv").splitlines()), 4)
            # Каждый запуск начинается с исходной маски, а не с предыдущего отбора.
            reset = json.loads(self.request(query + "&geometry=0&closing_radius=0", b""))
            self.assertEqual(reset["summary"]["pixels"], 74)
            self.assertEqual(reset["summary"]["components_after"], 3)
            self.assertEqual(self.request(result["base"] + reset["image"]), original_png)
        self.assertEqual(self.request(result["base"] + result["layers"]["mask"]), original_png)

    def test_downlink_export_and_ground_viewer_use_only_transmitted_package(self):
        rng = np.random.default_rng(2026)
        cube = rng.integers(10, 90, (12, 14, 5), dtype=np.uint8)
        cube[4:7, 6:9] = np.array([250, 2, 245, 5, 230], dtype=np.uint8)
        raw = b"RWW!" + cube.transpose(0, 2, 1).tobytes()
        result = json.loads(self.request("/analyze?x=14&k=5&header=4&anomaly=80", raw))
        key = result["base"].split("/")[2]
        self.assertTrue((self.root / key / "input.rww").is_file())

        exported = json.loads(self.request(f"/downlink-export?result={key}&margin=3", b""))
        self.assertGreater(exported["mask_pixels"], 0)
        self.assertGreater(exported["candidate_count"], 0)
        self.assertEqual(exported["spectral_channels"], 5)
        self.assertGreater(exported["package_bytes"], 0)
        archive_data = self.request(exported["download_url"])
        with ZipFile(io.BytesIO(archive_data)) as archive:
            names = set(archive.namelist())
            self.assertIn("manifest.json", names)
            self.assertIn("spectra.npz", names)
            self.assertIn("mask.bin", names)
            self.assertNotIn("input.rww", names)
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["detection"]["method"], "global_rx")
            self.assertEqual(manifest["scene"]["spectral_channels"], 5)

        received = json.loads(self.request("/ground-viewer/open", archive_data))
        self.assertEqual(received["manifest"]["schema"], "hyperspectral-rww-downlink/1.0")
        self.assertEqual(len(received["candidates"]), exported["candidate_count"])
        for name in ("quicklook", "mask", "overlay"):
            image = self.request(received["assets"][name])
            with Image.open(io.BytesIO(image)) as opened:
                self.assertEqual(opened.size, (14, 12))
        candidate_id = received["candidates"][0]["candidate_id"]
        spectrum = json.loads(self.request(received["candidate_spectrum_base"] + str(candidate_id)))
        self.assertEqual(spectrum["candidate_id"], candidate_id)
        self.assertEqual(len(spectrum["object_mean_spectrum"]), 5)
        self.assertEqual(len(spectrum["background_mean_spectrum"]), 5)

    def test_mask_filter_validation_and_missing_result(self):
        cube = np.random.default_rng(42).integers(1, 256, (6, 8, 4), dtype=np.uint8)
        result = json.loads(self.request("/analyze?x=8&k=4&header=0&method=local_rx&inner=1&outer=5", cube.transpose(0, 2, 1).tobytes()))
        query = "/filter-mask?result=" + result["base"].split("/")[2]
        filtered = json.loads(self.request(query + "&closing_radius=1&geometry=1&max_length=5", b""))
        self.assertEqual(filtered["method"], "local_rx")
        self.request(result["base"] + filtered["image"])
        for suffix in ("&closing_radius=13", "&geometry=1&min_area=20&max_area=5", "&max_elongation=nan",
                       "&min_extent=2", "&geometry=yes", "&connectivity=6", "&min_area=1.5",
                       "&percentile=0", "&percentile=100", "&percentile=nan", "&percentile=inf", "&percentile=wrong"):
            with self.subTest(suffix=suffix), self.assertRaises(HTTPError) as invalid:
                self.request(query + suffix, b"")
            self.assertEqual(invalid.exception.code, 400)
            self.assertTrue(json.load(invalid.exception)["error"])
        with self.assertRaises(HTTPError) as invalid:
            self.request(query, b"x")
        self.assertEqual(invalid.exception.code, 400)
        with self.assertRaises(HTTPError) as missing:
            self.request("/filter-mask?result=" + "0" * 32, b"")
        self.assertEqual(missing.exception.code, 404)
        self.assertTrue(json.load(missing.exception)["error"])

    def test_threshold_changes_reuse_score_maps_for_every_method(self):
        cube = np.random.default_rng(42).integers(1, 256, (7, 8, 4), dtype=np.uint8)
        cube[0, 0] = 0
        for method in METHODS:
            query = f"/analyze?x=8&k=4&header=0&method={method}&inner=1&outer=5&reference=pixel&pixel_x=1&pixel_y=1"
            result = json.loads(self.request(query, cube.transpose(0, 2, 1).tobytes()))
            math_name = "mahalanobis" if method == "global_rx" else method
            original_zip = self.request(result["base"] + "archive.zip")
            with ZipFile(io.BytesIO(original_zip)) as bundle:
                original_score = bundle.read(math_name + "/distance_map.npy")
                original_mask = bundle.read(math_name + "/anomaly_mask.npy")
                scores = np.load(io.BytesIO(original_score))
            key = result["base"].split("/")[2]
            with patch("web_app.analyze_rww", side_effect=AssertionError("Повторный спектральный расчёт")):
                for percentile in (50, 90, 25):
                    with self.subTest(method=method, percentile=percentile):
                        payload = json.loads(self.request(f"/filter-mask?result={key}&percentile={percentile}", b""))
                        value = np.percentile(scores[np.isfinite(scores)], percentile)
                        expected = np.isfinite(scores) & (scores > value)
                        self.assertEqual(payload["threshold"]["percentile"], percentile)
                        self.assertAlmostEqual(payload["threshold"]["value"], value)
                        self.assertEqual(payload["summary"]["pixels"], int(expected.sum()))
                        for name in ("overlay", "raw_overlay"):
                            with Image.open(io.BytesIO(self.request(result["base"] + payload[name]))) as image:
                                self.assertEqual(image.mode, "RGBA")
                                np.testing.assert_array_equal(np.asarray(image)[:, :, 3], expected.astype(np.uint8) * 217)
                        self.assertEqual(self.request(result["base"] + payload["image"]), self.request(result["base"] + payload["raw_image"]))
                        with ZipFile(io.BytesIO(self.request(result["base"] + "archive.zip"))) as bundle:
                            self.assertEqual(bundle.read(math_name + "/distance_map.npy"), original_score)
                            self.assertEqual(bundle.read(math_name + "/anomaly_mask.npy"), original_mask)
                            np.testing.assert_array_equal(np.load(io.BytesIO(bundle.read("filtered/threshold_mask.npy"))), expected)
                            np.testing.assert_array_equal(np.load(io.BytesIO(bundle.read("filtered/anomaly_mask.npy"))), expected)
                            settings = json.loads(bundle.read("filtered/parameters.json"))
                            self.assertEqual(settings["threshold"]["percentile"], percentile)
                            self.assertEqual(settings["order"][0], "threshold")
                            self.assertNotIn("percentile", settings["calculation"])

    def test_large_invalid_upload_returns_same_detail_as_precheck(self):
        size = 4 * 1024**2 + 1
        query = "x=1392&k=128&header=1024"
        errors = []
        for path, body in ((f"/validate?{query}&size={size}", None),
                           ("/analyze?" + query, bytes(size))):
            with self.assertRaises(HTTPError) as invalid:
                self.request(path, body)
            self.assertEqual(invalid.exception.code, 400)
            errors.append(json.load(invalid.exception)["error"])
        self.assertEqual(*errors)
        self.assertIn("Сверьте", errors[0])

    def test_invalid_geometry_and_percentiles(self):
        for query in ("x=7&k=3&header=0", "x=0&k=2&header=0",
                      "x=3&k=2&header=0&lower=98&upper=1",
                      "x=3&k=2&header=0&anomaly=nan"):
            with self.subTest(query=query), self.assertRaises(HTTPError) as raised:
                self.request("/analyze?" + query, bytes(24))
            self.assertEqual(raised.exception.code, 400)
            self.assertTrue(json.load(raised.exception)["error"])

    def test_spatial_preview_and_all_analysis_methods_use_same_float_cube(self):
        from spectral_methods import local_rx_map, spectral_angle_map

        for packed12 in (False, True):
            with self.subTest(packed12=packed12):
                rng = np.random.default_rng(42)
                cube = rng.integers(1, 4096 if packed12 else 256, (6, 8, 4), dtype=np.uint16)
                flat = cube.transpose(0, 2, 1).ravel()
                if packed12:
                    pairs = flat.reshape(-1, 2)
                    groups = np.empty((len(pairs), 3), dtype=np.uint8)
                    groups[:, :2] = pairs >> 4
                    groups[:, 2] = (pairs[:, 0] & 15) | ((pairs[:, 1] & 15) << 4)
                    raw = pack("<8I", 1024, 0, 0, 48, 0, 0, 4, 8).ljust(1024, b"\0") + groups.tobytes()
                    geometry = "geometry=auto"
                else:
                    raw = flat.astype(np.uint8).tobytes()
                    geometry = "x=8&k=4&header=0"
                query = geometry + "&spatial_h=1000&spatial_v=0.57&spatial_nu=2&spatial_gsd=0.57"
                req = Request(self.url + "/spatial?" + query, data=raw, headers={"X-RWW-Client": "web"})
                with patch("web_app.analyze_rww", side_effect=AssertionError("Предпросмотр не запускает анализ")):
                    with urlopen(req, timeout=30) as response:
                        plan = json.loads(response.headers["X-RWW-Spatial"])
                        preview = np.frombuffer(response.read(), dtype="<f4").reshape(plan["result_shape_yxk"])
                self.assertEqual(preview.shape, (3, 5, 4))
                self.assertEqual(plan["source_shape_yxk"], [6, 8, 4])
                self.assertTrue(np.any(preview != np.floor(preview)))
                # Независимый эталон площади: Y — пары строк, X — 1.5 исходных пикселя.
                for j in range(3):
                    for i in range(5):
                        weights = np.array([max(0, min((i+1)*1.5, x+1) - max(i*1.5, x)) for x in range(8)])
                        expected = np.sum(cube[j*2:j*2+2] * weights[None, :, None], axis=(0, 1)) / 3
                        np.testing.assert_allclose(preview[j, i], expected, rtol=1e-7)
                samples = preview.reshape(-1, 4).astype(np.float64)
                mean = samples.mean(axis=0)
                cov = np.cov(samples.T)
                delta = samples - mean
                expected_global = np.sum((delta @ np.linalg.pinv(cov)) * delta, axis=1).reshape(3, 5)
                for method in METHODS:
                    result = json.loads(self.request("/analyze?" + query + "&method=" + method +
                        "&reference=pixel&pixel_x=4&pixel_y=2&inner=1&outer=3&components=0", raw))
                    self.assertEqual((result["y"], result["x"], result["k"]), preview.shape)
                    self.assertEqual(result["spatial"], plan)
                    np.testing.assert_allclose(result["spectrum"], mean)
                    folder = "mahalanobis" if method == "global_rx" else method
                    with ZipFile(io.BytesIO(self.request(result["base"] + "archive.zip"))) as bundle:
                        self.assertEqual(json.loads(bundle.read("spatial.json")), plan)
                        self.assertEqual(json.loads(bundle.read(folder + "/parameters.json"))["spatial"], plan)
                        distance = np.load(io.BytesIO(bundle.read(folder + "/distance_map.npy")))
                        if method == "sam":
                            target = np.load(io.BytesIO(bundle.read("sam/reference_spectrum.npy")))
                            np.testing.assert_array_equal(target, preview[2, 4])
                            expected = spectral_angle_map(preview, "pixel", pixel=(4, 2))
                        elif method in CONTRASTS or method in CONTROLS:
                            expected, _ = contrast_map(preview, method, inner=1, outer=3)
                        elif method == "local_rx":
                            expected, _ = local_rx_map(preview, mean, cov, inner=1, outer=3, components=0)
                        else:
                            expected = expected_global
                        np.testing.assert_allclose(distance, expected, rtol=1e-7, atol=1e-10)
                        with Image.open(io.BytesIO(bundle.read("visualization/rgb.png"))) as image:
                            self.assertEqual(image.size, (5, 3))
                    self.request("/filter-mask?result=" + result["base"].split("/")[2] +
                                 "&geometry=1&min_area=2&max_area=4", b"")
                    with ZipFile(io.BytesIO(self.request(result["base"] + "archive.zip"))) as bundle:
                        settings = json.loads(bundle.read("filtered/parameters.json"))
                        self.assertEqual(settings["calculation"]["spatial"], plan)
                        self.assertAlmostEqual(settings["physical_scale"]["min_area_m2"], 2 * 0.57**2)
                # Обычный анализ того же файла без параметров использует исходные размеры.
                original = json.loads(self.request("/analyze?" + geometry, raw))
                self.assertEqual((original["y"], original["x"], original["k"]), cube.shape)
                self.assertIsNone(original["spatial"])

    def test_spatial_validation_and_active_pixel_bounds(self):
        raw = bytes(range(48))
        base = "x=6&k=2&header=0"
        spatial = "&spatial_h=1000&spatial_v=0.38&spatial_nu=1&spatial_gsd=0.76"
        for query in (base, base + "&spatial_h=1000",
                      base + spatial.replace("0.76", "0.1"),
                      base + spatial.replace("1000", "nan"),
                      base + spatial.replace("0.76", "100")):
            with self.subTest(query=query), self.assertRaises(HTTPError) as invalid:
                self.request("/spatial?" + query, raw)
            self.assertEqual(invalid.exception.code, 400)
        with self.assertRaises(HTTPError) as invalid:
            self.request("/analyze?" + base + spatial +
                         "&method=sam&reference=pixel&pixel_x=4&pixel_y=0", raw)
        self.assertEqual(invalid.exception.code, 400)
        self.assertIn("границами", json.load(invalid.exception)["error"])

    def test_spatial_plan_accepts_large_geometry(self):
        for y, x, k in ((4323, 1392, 128), (70000, 2, 2), (2, 17000, 513)):
            with self.subTest(y=y, x=x, k=k):
                query = f"y={y}&x={x}&k={k}&spatial_h=1000&spatial_v=0.38&spatial_nu=1&spatial_gsd=0.38"
                plan = json.loads(self.request("/spatial-plan?" + query))
                self.assertEqual(plan["source_shape_yxk"], [y, x, k])
                self.assertEqual(plan["result_shape_yxk"], [y, x, k])

    def test_spatial_plan_without_file_matches_resampling_and_validates_geometry(self):
        from spatial_resampling import spatial_plan

        query = "x=696&y=4971&k=64&spatial_h=2000&spatial_v=30&spatial_nu=25&spatial_gsd=10"
        with patch("web_app.load_rww_cube", side_effect=AssertionError("Не нужен RWW")), \
                patch("web_app.analyze_rww", side_effect=AssertionError("Не нужен анализ")):
            plan = json.loads(self.request("/spatial-plan?" + query))
        self.assertEqual(plan, spatial_plan((4971, 696, 64), 2000, 30, 25, 10))
        self.assertEqual(plan["result_shape_yxk"], [596, 52, 64])
        self.assertAlmostEqual(plan["cropped_m"]["x"], 8.96)
        self.assertAlmostEqual(plan["cropped_m"]["y"], 5.2)
        for invalid in ("", query.replace("y=4971", "y=0"),
                        query.replace("k=64", "k=1"),
                        query.replace("spatial_gsd=10", "spatial_gsd=0.1"),
                        query.replace("spatial_gsd=10", "spatial_gsd=nan")):
            with self.subTest(query=invalid), self.assertRaises(HTTPError) as error:
                self.request("/spatial-plan?" + invalid)
            self.assertEqual(error.exception.code, 400)

    def test_mat_preview_analysis_ground_truth_and_downlink(self):
        from scipy.io import savemat

        rng = np.random.default_rng(20261220)
        cube = rng.integers(10, 200, size=(12, 14, 5), dtype=np.uint16)
        cube[4:7, 6:9] = np.array([250, 2, 245, 5, 230], dtype=np.uint16)
        ground_truth = np.zeros((12, 14), dtype=np.uint8)
        ground_truth[4:7, 6:9] = 1
        buffer = io.BytesIO()
        savemat(buffer, {"data": cube, "map": ground_truth})
        body = buffer.getvalue()

        preview_request = Request(self.url + "/mat-preview", data=body,
                                  headers={"X-RWW-Client": "web"})
        with urlopen(preview_request, timeout=30) as response:
            meta = json.loads(response.headers["X-MAT-Meta"])
            preview = np.frombuffer(response.read(), dtype="<f4").reshape(meta["y"], meta["x"], meta["k"])
        self.assertEqual((meta["y"], meta["x"], meta["k"]), cube.shape)
        self.assertEqual(meta["input_format"], "mat")
        self.assertEqual(meta["variable"], "data")
        self.assertEqual(meta["axis_order"], "yxk")
        self.assertTrue(meta["ground_truth_available"])
        self.assertEqual(meta["ground_truth_variable"], "map")
        np.testing.assert_allclose(preview, cube.astype(np.float32))

        result = json.loads(self.request("/analyze?format=mat&method=global_rx&anomaly=80", body))
        self.assertEqual((result["y"], result["x"], result["k"]), cube.shape)
        self.assertEqual(result["input_format"], "mat")
        self.assertEqual(result["encoding"], "MAT")
        self.assertEqual(result["input_config"]["variable"], "data")
        self.assertEqual(result["ground_truth"]["variable"], "map")
        self.assertEqual(result["ground_truth"]["positive_pixels"], 9)
        self.assertEqual(result["ground_truth"]["image"], "ground_truth.png")
        with Image.open(io.BytesIO(self.request(result["base"] + "ground_truth.png"))) as image:
            self.assertEqual(image.size, (14, 12))
            self.assertEqual(int((np.asarray(image) > 0).sum()), 9)

        with ZipFile(io.BytesIO(self.request(result["base"] + "archive.zip"))) as bundle:
            labels = np.load(io.BytesIO(bundle.read("ground_truth.npy")), allow_pickle=False)
            np.testing.assert_array_equal(labels, ground_truth)
            active = np.load(io.BytesIO(bundle.read("ground_truth_active.npy")), allow_pickle=False)
            np.testing.assert_array_equal(active, ground_truth != 0)

        key = result["base"].split("/")[2]
        exported = json.loads(self.request(f"/downlink-export?result={key}&margin=2", b""))
        self.assertGreater(exported["candidate_count"], 0)
        self.assertEqual(exported["spectral_channels"], 5)
