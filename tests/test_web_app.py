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


class WebAnalysisTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, root=Path(directory.name)))
        self.addCleanup(server.server_close)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def request(self, path, body=None):
        req = Request(self.url + path, data=body, headers={"X-RWW-Client": "web"})
        with urlopen(req, timeout=30) as response:
            return response.read()

    def test_packed12_upload_and_window(self):
        # 0xABC, 0x123, 0x000, 0xFFF. Первые два отсчёта — канал 1.
        prefix = pack("<8I", 1024, 0, 0, 6, 0, 0, 2, 2)
        raw = prefix.ljust(1024, b"\0") + bytes.fromhex("AB 12 3C 00 FF F0")
        query = "geometry=auto&view=channel&number=1&black=0&white=4095"
        self.assertTrue(json.loads(self.request(
            f"/validate?{query}&size={len(raw)}&prefix={prefix.hex()}"))["ok"])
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

    def test_preview_metadata_and_demo_do_not_start_analysis(self):
        with patch("web_app.analyze_rww") as analysis:
            for path in ("/preview.js", "/viewport.js"):
                self.assertTrue(self.request(path))
            demo = self.request("/demo.rww")
            query = f"/validate?geometry=auto&size={len(demo)}&prefix={demo[:32].hex()}"
            meta = json.loads(self.request(query))
            self.assertEqual((meta["x"], meta["y"], meta["k"]), (320, 176, 16))
            self.assertEqual(meta["header"], 1024)
            self.assertFalse(meta["packed12"])
            self.assertEqual(meta["rgb"], [5, 2, 0])
            analysis.assert_not_called()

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

    def test_demo_and_page(self):
        for path in ("/", "/app.css", "/app.js"):
            self.assertTrue(self.request(path))
        result = json.loads(self.request("/demo", b""))
        self.assertEqual((result["x"], result["y"], result["k"]), (320, 176, 16))
        self.assertGreater(result["count"], 0)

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
