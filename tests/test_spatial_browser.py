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
                            if width >= 1440:
                                page.locator("#tools-expand").click()
                                expect(page.locator("#tools")).to_have_attribute("data-roomy", "true")
                            page.locator("#tab-spatial").click()
                            if width >= 1440:
                                self.assertEqual(page.locator(".spatial-scroll").evaluate("(el) => getComputedStyle(el).display"), "grid")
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


    def test_compact_viewer_toolbar(self):
        with TemporaryDirectory() as temp:
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, root=Path(temp)))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch()
                    for width, height in ((375, 812), (1440, 900)):
                        with self.subTest(width=width, height=height):
                            page = browser.new_page(viewport={"width": width, "height": height})
                            errors = []
                            page.on("pageerror", lambda error: errors.append(str(error)))
                            page.goto(f"http://127.0.0.1:{server.server_port}")
                            expect(page.locator(".mast, .work-head")).to_have_count(0)
                            expect(page.locator('link[rel="icon"]')).to_have_attribute("href", "/favicon.svg")
                            for name in ("browse", "tools-toggle", "save-png", "zoom"):
                                expect(page.locator(".toolbar #" + name)).to_be_visible()
                            expect(page.locator("#browse")).to_be_enabled()
                            expect(page.locator("#tools-toggle")).to_be_enabled()
                            expect(page.locator("#save-png")).to_be_disabled()
                            raw = pack("<8I", 1024, 0, 0, 32, 0, 0, 4, 8).ljust(1024, b"\0")
                            raw += bytes((i * 13 + 1) % 256 for i in range(6 * 8 * 4))
                            with page.expect_file_chooser() as chooser:
                                page.locator("#browse").click()
                            chooser.value.set_files({"name": "compact.rww",
                                "mimeType": "application/octet-stream", "buffer": raw})
                            expect(page.locator("#save-png")).to_be_enabled()
                            self.assertLess(page.locator(".toolbar").bounding_box()["y"], 15)
                            if width >= 1440:
                                self.assertLessEqual(page.locator(".toolbar").bounding_box()["height"], 42)
                            self.assertTrue(page.evaluate("() => document.documentElement.scrollWidth <= innerWidth && document.documentElement.scrollHeight <= innerHeight"))
                            if width <= 800:
                                page.locator("#tools-toggle").click()
                            page.locator("#tab-file").click()
                            expect(page.locator("#file-title")).to_have_text("compact.rww")
                            expect(page.locator("#file-title")).to_be_visible()
                            page.locator("#tools-close" if width <= 800 else "#tools-toggle").click()
                            expect(page.locator("#tools")).to_be_hidden()
                            with page.expect_download() as download:
                                page.locator("#save-png").click()
                            self.assertTrue(download.value.suggested_filename.endswith(".png"))
                            self.assertEqual(errors, [])
                            page.close()
                    browser.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_sidebar_layout_and_all_tabs(self):
        with TemporaryDirectory() as temp:
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, root=Path(temp)))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch()
                    for width, height in ((375, 812), (900, 480), (1440, 900)):
                        with self.subTest(width=width, height=height):
                            page = browser.new_page(viewport={"width": width, "height": height})
                            errors = []
                            page.on("pageerror", lambda error: errors.append(str(error)))
                            page.goto(f"http://127.0.0.1:{server.server_port}")
                            raw = pack("<8I", 1024, 0, 0, 32, 0, 0, 4, 8).ljust(1024, b"\0")
                            raw += bytes((i * 13 + 1) % 256 for i in range(6 * 8 * 4))
                            page.locator("#source").set_input_files({"name": "sidebar.rww",
                                "mimeType": "application/octet-stream", "buffer": raw})
                            expect(page.locator("#save-png")).to_be_enabled()
                            if width <= 800:
                                expect(page.locator("#tools")).to_be_hidden()
                                page.locator("#tools-toggle").click()
                            expect(page.locator("#tools")).to_be_visible()
                            expect(page.locator("#spatial-active-mode")).to_have_text("Исходный RWW")
                            # Все вкладки видимы без горизонтального переполнения.
                            def assert_layout():
                                self.assertTrue(page.evaluate("""() => {
                                    const tabs = [...document.querySelectorAll('[role=tab]')];
                                    const tools = document.getElementById('tools');
                                    return tabs.every(t => t.scrollWidth <= t.clientWidth + 1)
                                        && tools.scrollWidth <= tools.clientWidth + 1
                                        && document.documentElement.scrollWidth <= innerWidth
                                        && document.documentElement.scrollHeight <= innerHeight;
                                }"""))
                            assert_layout()
                            if width > 800:
                                start = page.locator("#tools").bounding_box()["width"]
                                page.locator("#tools-expand").click()
                                expanded = page.locator("#tools").bounding_box()["width"]
                                self.assertGreater(expanded, start)
                                assert_layout()
                                page.locator("#tools-expand").click()
                                self.assertAlmostEqual(page.locator("#tools").bounding_box()["width"], start, delta=2)
                                handle = page.locator("#tools-resize")
                                handle.focus()
                                page.keyboard.press("ArrowLeft")
                                self.assertGreater(page.locator("#tools").bounding_box()["width"], start)
                                handle.dblclick()
                                self.assertAlmostEqual(page.locator("#tools").bounding_box()["width"], start, delta=2)
                                rect = handle.bounding_box()
                                page.mouse.move(rect["x"]+rect["width"]/2, rect["y"]+rect["height"]/2)
                                page.mouse.down()
                                page.mouse.move(rect["x"]-35, rect["y"]+rect["height"]/2, steps=4)
                                page.mouse.up()
                                self.assertGreater(page.locator("#tools").bounding_box()["width"], start)
                                handle.dblclick()
                            if width >= 1440:
                                page.locator("#tools-expand").click()
                                expect(page.locator("#tools")).to_have_attribute("data-roomy", "true")
                            page.locator("#tools-density").click()
                            expect(page.locator("#tools")).to_have_attribute("data-density", "comfortable")
                            assert_layout()
                            page.locator("#tools-density").click()
                            expect(page.locator("#tools")).to_have_attribute("data-density", "compact")
                            page.locator("#tools-close").click()
                            expect(page.locator("#tools")).to_be_hidden()
                            expect(page.locator("#tools-toggle")).to_have_attribute("aria-expanded", "false")
                            page.locator("#tools-toggle").click()
                            expect(page.locator("#tools")).to_be_visible()
                            # Просмотр и контраст, включая переход и сброс.
                            page.locator("#tab-view").click()
                            page.locator("#mode-channel").click()
                            expect(page.locator("#channel-tools")).to_be_visible()
                            page.locator("#view-to-contrast").click()
                            expect(page.locator("#contrast-settings")).to_be_visible()
                            page.locator("#lower").fill("5")
                            page.locator("#contrast-reset").click()
                            expect(page.locator("#lower")).to_have_value("1")
                            expect(page.locator("#upper")).to_have_value("98")
                            assert_layout()
                            # Файл: профиль и поля доступны, кнопка применения не обрезается.
                            page.locator("#tab-file").click()
                            page.locator("#preset").select_option("custom")
                            expect(page.locator("#manual")).to_be_visible()
                            expect(page.locator("#geometry-info")).to_contain_text("8 × 6")
                            self.assertLessEqual(page.locator("#reopen").bounding_box()["y"] +
                                                 page.locator("#reopen").bounding_box()["height"], height)
                            assert_layout()
                            # Маска до анализа объясняет, почему управление отключено.
                            page.locator("#tab-mask").click()
                            expect(page.locator("#mask-context")).to_contain_text("Сначала рассчитайте")
                            expect(page.locator("#apply-mask")).to_be_disabled()
                            page.locator("#tab-analysis").click()
                            page.locator("#analysis-method").select_option("local_rx")
                            expect(page.locator("#rx-controls")).to_be_visible()
                            expect(page.locator("#local-controls")).to_be_visible()
                            if width >= 1440:
                                self.assertEqual(page.locator("#analysis-controls").evaluate("(el) => getComputedStyle(el).display"), "grid")
                            page.locator("#analysis-method").select_option("sam")
                            expect(page.locator("#sam-controls")).to_be_visible()
                            page.locator("#analysis-method").select_option("mad")
                            expect(page.locator("#contrast-bands-controls")).to_be_visible()
                            page.locator("#contrast-preset").click()
                            expect(page.locator("#inner-window")).to_have_value("3")
                            expect(page.locator("#outer-window")).to_have_value("11")
                            assert_layout()
                            page.locator("#analyze").click()
                            expect(page.locator("#result-view")).to_have_value("mad_distance", timeout=15000)
                            expect(page.locator("#mask-method")).to_have_value("mad")
                            page.locator("#analysis-method").select_option("global_rx")
                            expect(page.locator("#analyze")).to_be_enabled()
                            page.locator("#analyze").click()
                            expect(page.locator("#result-view")).to_have_value("distance", timeout=15000)
                            expect(page.locator("#download")).to_be_visible(timeout=15000)
                            expect(page.locator("#analysis-to-mask")).to_be_enabled()
                            page.locator("#analysis-to-mask").click()
                            expect(page.locator("#mask-settings")).to_be_visible()
                            page.locator("#mask-mode-filters").click()
                            page.locator("#geometry-enabled").check()
                            if width >= 1440:
                                self.assertEqual(page.locator("#geometry-filters").evaluate("(el) => getComputedStyle(el).display"), "grid")
                            page.locator("#filter-min-area").fill("1")
                            page.locator("#filter-max-area").fill("1000")
                            page.locator("#apply-mask").click()
                            expect(page.locator("#show-filtered-mask")).to_be_enabled(timeout=15000)
                            expect(page.locator("#mask-status")).to_contain_text("Пикселей")
                            for name in ("apply-mask", "reset-mask", "show-raw-mask", "show-filtered-mask"):
                                box = page.locator("#" + name).bounding_box()
                                self.assertLessEqual(box["y"]+box["height"], height)
                            assert_layout()
                            # После скрытия/показа результаты и настройки сохраняются.
                            page.locator("#tools-close").click()
                            page.locator("#tools-toggle").click()
                            expect(page.locator("#mask-settings")).to_be_visible()
                            expect(page.locator("#filter-min-area")).to_have_value("1")
                            expect(page.locator("#show-filtered-mask")).to_be_enabled()
                            page.locator("#tab-spatial").click()
                            expect(page.locator("#spatial-settings")).to_be_visible()
                            assert_layout()
                            # Плотность и ширина сохраняются в браузере.
                            page.locator("#tools-density").click()
                            if width > 800:
                                if page.locator("#tools-expand").get_attribute("aria-pressed") == "false":
                                    page.locator("#tools-expand").click()
                                saved_width = page.locator("#tools").bounding_box()["width"]
                            page.reload()
                            if width <= 800:
                                page.locator("#tools-toggle").click()
                            expect(page.locator("#tools")).to_have_attribute("data-density", "comfortable")
                            if width > 800:
                                self.assertAlmostEqual(page.locator("#tools").bounding_box()["width"], saved_width, delta=2)
                            self.assertEqual(errors, [])
                            page.close()
                    browser.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()
