"""Сквозная проверка GSD в Chromium, без реального авиационного файла."""

from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

try:
    from playwright.sync_api import sync_playwright, expect
except ImportError:
    sync_playwright = None
from web_app import Handler


@unittest.skipIf(sync_playwright is None, "Для браузерной проверки установите Playwright")
class SpatialBrowserTests(unittest.TestCase):
    def test_responsive_gsd_workflow(self):
        with TemporaryDirectory() as temp:
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, root=Path(temp)))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch()
                    for width, height in ((375, 812), (1024, 650), (1440, 900)):
                        with self.subTest(width=width, height=height):
                            page = browser.new_page(viewport={"width": width, "height": height})
                            errors = []
                            page.on("pageerror", lambda error: errors.append(str(error)))
                            page.goto(f"http://127.0.0.1:{server.server_port}")
                            raw = pack("<8I", 1024, 0, 0, 32, 0, 0, 4, 8).ljust(1024, b"\0")
                            raw += bytes((i * 13 + 1) % 256 for i in range(6 * 8 * 4))
                            page.locator("#source").set_input_files({"name": "synthetic.rww",
                                "mimeType": "application/octet-stream", "buffer": raw})
                            expect(page.locator("#save-png")).to_be_enabled()
                            if width <= 800:
                                page.locator("#tools-toggle").click()
                            page.locator("#tab-spatial").click()
                            self.assertTrue(page.evaluate("""() => {
                                const tabs = [...document.querySelectorAll('[role=tab]')];
                                return tabs.every(t => t.scrollWidth <= t.clientWidth + 1)
                                    && document.documentElement.scrollWidth <= innerWidth
                                    && document.documentElement.scrollHeight <= innerHeight;
                            }"""))
                            expect(page.locator("#spatial-apply")).to_be_disabled()
                            for name, value in (("h", "1000"), ("v", "0.38"), ("nu", "1"), ("gsd", "0.76")):
                                page.locator("#spatial_" + name).fill(value)
                            expect(page.locator("#spatial-preview-state")).to_have_text("Предварительно")
                            expect(page.locator("#spatial-compare-nx")).to_have_text("4")
                            expect(page.locator("#spatial-compare-ny")).to_have_text("3")
                            expect(page.locator("#spatial-active-mode")).to_have_text("Исходный RWW")
                            expect(page.locator("#spatial-apply")).to_be_enabled()
                            # Кнопка не исчезает за пределами панели даже в низком окне.
                            button = page.locator("#spatial-apply").bounding_box()
                            self.assertLessEqual(button["y"] + button["height"], height)
                            page.locator("#spatial-apply").click()
                            expect(page.locator("#spatial-preview-state")).to_have_text("Применено")
                            expect(page.locator("#spatial-reset")).to_be_enabled()
                            expect(page.locator("#spatial-apply")).to_be_disabled()
                            expect(page.locator("#save-png")).to_be_enabled()
                            self.assertEqual(page.locator("#raster").evaluate("(canvas) => [canvas.width,canvas.height]"), [4,3])
                            page.locator("#spatial_gsd").fill("0.1")
                            expect(page.locator("#spatial-preview-state")).to_have_text("Ошибка")
                            expect(page.locator("#spatial-active-mode")).to_contain_text("Укрупнённый")
                            expect(page.locator("#spatial-apply")).to_be_disabled()
                            page.locator("#spatial-undo-draft").click()
                            expect(page.locator("#spatial_gsd")).to_have_value("0.76")
                            expect(page.locator("#spatial-preview-state")).to_have_text("Применено")
                            page.locator("#spatial-to-analysis").click()
                            expect(page.locator("#analysis-settings")).to_be_visible()
                            expect(page.locator("#download")).to_be_hidden()
                            page.locator("#tab-spatial").click()
                            page.locator("#spatial-reset").click()
                            expect(page.locator("#spatial-active-mode")).to_have_text("Исходный RWW")
                            expect(page.locator("#spatial-apply")).to_be_enabled()
                            expect(page.locator("#save-png")).to_be_enabled()
                            self.assertEqual(page.locator("#raster").evaluate("(canvas) => [canvas.width,canvas.height]"), [8,6])
                            self.assertEqual(errors, [])
                            page.close()
                    browser.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()
