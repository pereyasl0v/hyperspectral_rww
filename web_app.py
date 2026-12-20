"""Локальное веб-приложение. Запуск: python web_app.py"""

import argparse
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

from main import analyze_rww, load_rww_cube, LOWER_PERCENTILE, UPPER_PERCENTILE, ANOMALY_PERCENTILE
from spatial_resampling import resample_cube, spatial_plan
from mask_filters import MaskFilterConfig, filter_mask, save_regions
from mahalanobis.overlay import highlight_anomalies
from mahalanobis.anomaly_mask import calculate_percentile_threshold
from mahalanobis.image_saver import save_mask_layer
from visualization.rgb_image_saver import save_rgb_image
from rww_reader import RWWConfig, detect_config
from mat_reader import MATConfig, read_mat_cube
from visualization.rgb_builder import rgb_indices
from local_contrast import METHODS, validate_method
from compute_backend import compute_info
from downlink import build_downlink_package, candidate_spectrum, extract_downlink_archive

SCORE_DIRS = "|".join(re.escape(m) for m in METHODS if m != "global_rx")

ASSETS = Path(__file__).with_name("web")
KEEP_RESULTS = 3
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/favicon.svg": ("favicon.svg", "image/svg+xml"),
          "/preview.js": ("preview.js", "text/javascript"),
          "/viewport.js": ("viewport.js", "text/javascript"),
          "/app.css": ("app.css", "text/css"), "/app.js": ("app.js", "text/javascript"),
          "/ground-viewer": ("ground_viewer.html", "text/html; charset=utf-8"),
          "/ground-viewer.css": ("ground_viewer.css", "text/css"),
          "/ground-viewer.js": ("ground_viewer.js", "text/javascript")}


def read_parameters(query, size, prefix=b"", mat_config=None):
    defaults = RWWConfig()
    args = parse_qs(query, keep_blank_values=True)
    try:
        x = int(args.get("x", [defaults.x_size])[0])
        k = int(args.get("k", [defaults.k_size])[0])
        header = int(args.get("header", [defaults.header_size])[0])
        lower = float(args.get("lower", [LOWER_PERCENTILE])[0])
        upper = float(args.get("upper", [UPPER_PERCENTILE])[0])
        anomaly = float(args.get("anomaly", [ANOMALY_PERCENTILE])[0])
        inner = int(args.get("inner", [5])[0])
        outer = int(args.get("outer", [21])[0])
        bands = int(args.get("bands", [12])[0])
        components = int(args.get("components", [8])[0])
    except ValueError:
        raise ValueError("Параметры должны быть числами") from None
    file_format = args.get("format", ["rww"])[0].lower()
    if file_format not in ("rww", "mat"):
        raise ValueError("Поддерживаются форматы RWW и MATLAB MAT")
    method = args.get("method", ["global_rx"])[0]
    reference = args.get("reference", ["local"])[0]
    backend = args.get("backend", ["auto"])[0]
    if backend not in ("auto", "cpu", "gpu"):
        raise ValueError("Вычислитель должен быть auto, cpu или gpu")
    validate_method(method, reference, inner, outer, bands)
    if reference not in ("local", "mean", "pixel") or components not in (0, 8, 16):
        raise ValueError("Проверьте эталон SAM и число компонент RX")
    pixel = None
    if method == "sam" and reference == "pixel":
        try:
            pixel = tuple(int(args[name][0]) for name in ("pixel_x", "pixel_y"))
        except (KeyError, ValueError):
            raise ValueError("Выберите эталонный пиксель на изображении") from None

    if file_format == "mat":
        if mat_config is None:
            raise ValueError("Не удалось определить геометрию MATLAB MAT-файла")
        config = mat_config
        x, k, frames = config.x_size, config.k_size, config.y_size
    else:
        detected = detect_config(prefix)
        if args.get("geometry") == ["auto"]:
            if detected is None:
                raise ValueError("Не удалось распознать заголовок. Выберите профиль или задайте геометрию вручную.")
            header, x, k = detected.header_size, detected.x_size, detected.k_size
        elif detected and (header, x, k) != (detected.header_size, detected.x_size, detected.k_size):
            raise ValueError(f"В заголовке указано {detected.x_size} × {detected.k_size}. Выберите геометрию из заголовка.")
        config = detected or RWWConfig(header, x, k)
        if x < 1 or k < 2:
            raise ValueError("Ширина X должна быть положительной, число спектральных каналов K — не меньше 2")
        if not 0 <= header < size:
            raise ValueError(f"Файл — {size} байт. Заголовок должен быть от 0 до {size - 1} байт."
                             if size else "Выбран пустой файл")
        raw_size = size - header
        frame_size = config.frame_bytes
        frames, remainder = divmod(raw_size, frame_size)
        if remainder or not frames:
            message = (f"Файл — {size} байт, заголовок — {header}, RAW — {raw_size}. "
                       f"При {x} × {k} кадр занимает {frame_size} байт. "
                       f"Полных кадров — {frames}, остаток — {remainder} байт.")
            for width, channels in (() if detected else ((1392, 128), (696, 64))):
                rows, tail = divmod(raw_size, width * channels)
                if not tail and 2 <= rows * width:
                    message += (f" По длине подходит профиль {width} × {channels} ({rows} кадров)."
                                " Выберите его, если он соответствует настройкам съёмки.")
                    break
            else:
                message += " Сверьте X, K и размер заголовка с настройками съёмки."
            raise ValueError(message)

    if x < 1 or k < 2:
        raise ValueError("Ширина X должна быть положительной, число спектральных каналов K — не меньше 2")
    if frames * x < 2:
        raise ValueError("Для спектрального анализа необходимы как минимум два пространственных пикселя")
    spatial = None
    spatial_keys = ("spatial_h", "spatial_v", "spatial_nu", "spatial_gsd")
    if any(name in args for name in spatial_keys):
        try:
            spatial = tuple(float(args[name][0]) for name in spatial_keys)
        except (KeyError, ValueError):
            raise ValueError("Укажите все четыре численных параметра укрупнения") from None
        plan = spatial_plan((frames, x, k), *spatial)
        active_y, active_x, _ = plan["result_shape_yxk"]
    else:
        active_y, active_x = frames, x
    if pixel is not None and not (0 <= pixel[0] < active_x and 0 <= pixel[1] < active_y):
        raise ValueError("Эталонный пиксель за границами изображения")
    if not 0 <= lower < upper <= 100 or not 0 < anomaly < 100:
        raise ValueError("Нужны 0 ≤ нижний < верхний ≤ 100 и 0 < порог аномалий < 100")
    preview = None
    if args.get("view") == ["channel"]:
        try:
            preview = tuple(int(args[name][0]) for name in ("number", "black", "white"))
        except (KeyError, ValueError):
            raise ValueError("Укажите канал и обе границы яркости RAW") from None
        number, black, white = preview
        if not (1 <= number <= k and 0 <= black < white <= 65535):
            raise ValueError(f"Канал должен быть в диапазоне 1–{k}, окно RAW — от 0 до 65535")
    elif args.get("view") == ["reference"] and config.packed12 and (x, k) == (1392, 128):
        # Окно отображения из сопоставления с эталонным снимком. Расчёты используют исходный RAW.
        preview = (97, 89, 163)
    params = dict(lower=lower, upper=upper, anomaly=anomaly, preview=preview,
                  method=method, inner=inner, outer=outer, components=components,
                  reference=reference, pixel=pixel, bands=bands, backend=backend)
    if spatial is not None:
        params["spatial"] = spatial
    return config, params

class Handler(BaseHTTPRequestHandler):
    results_lock = Lock()

    def __init__(self, *args, root, **kwargs):
        self.root = root
        super().__init__(*args, **kwargs)

    def headers_for(self, status, content_type, size, download=None, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()

    def json(self, status, payload):
        if "error" in payload:
            self.log_error("%s", payload["error"])
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.headers_for(status, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def file(self, path, content_type, download=None):
        if not path.is_file():
            self.send_error(404)
            return
        with path.open("rb") as stream:
            self.headers_for(200, content_type, path.stat().st_size, download)
            shutil.copyfileobj(stream, self.wfile)

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path == "/spatial-plan":
            # Только геометрия: никакого чтения RWW, выделения куба или анализа.
            args = parse_qs(url.query, keep_blank_values=True)
            try:
                y, x, k = (int(args[name][0]) for name in ("y", "x", "k"))
                if x < 1 or y < 1 or k < 2 or y * x < 2:
                    raise ValueError("Недопустимые размеры исходного куба")
                values = tuple(float(args[name][0]) for name in
                               ("spatial_h", "spatial_v", "spatial_nu", "spatial_gsd"))
                plan = spatial_plan((y, x, k), *values)
            except (KeyError, ValueError) as error:
                message = str(error) if isinstance(error, ValueError) else "Укажите размеры куба и все параметры GSD"
                return self.json(400, {"error": message})
            return self.json(200, plan)
        if path == "/validate":
            try:
                size = int(parse_qs(url.query).get("size", [""])[0])
            except ValueError:
                return self.json(400, {"error": "Укажите размер файла в байтах"})
            if size < 0:
                return self.json(400, {"error": "Размер файла не может быть отрицательным"})
            try:
                text = parse_qs(url.query).get("prefix", [""])[0]
                if len(text) > 64:
                    raise ValueError("Слишком длинный префикс заголовка")
                config, params = read_parameters(url.query, size, bytes.fromhex(text))
            except ValueError as error:
                return self.json(400, {"error": str(error)})
            return self.json(200, {
                "ok": True, "x": config.x_size, "k": config.k_size,
                "y": (size - config.header_size) // config.frame_bytes,
                "header": config.header_size, "packed12": config.packed12,
                "bits_per_sample": config.bits_per_sample,
                "rgb": rgb_indices(config.k_size, 490, 1000), "preview": params["preview"],
                "compute": compute_info(),
            })
        if path in STATIC:
            name, mime = STATIC[path]
            return self.file(ASSETS / name, mime)
        ground_asset = re.fullmatch(r"/ground/([0-9a-f]{32})/(quicklook|mask|overlay)\.png", path)
        if ground_asset:
            key, name = ground_asset.groups()
            return self.file(self.root / "ground" / key / f"{name}.png", "image/png")
        ground_spectrum = re.fullmatch(r"/ground/([0-9a-f]{32})/candidate/(\d+)", path)
        if ground_spectrum:
            key, candidate_id = ground_spectrum.groups()
            try:
                payload = candidate_spectrum(self.root / "ground" / key, int(candidate_id))
            except (OSError, KeyError, ValueError):
                return self.send_error(404)
            return self.json(200, payload)
        match = re.fullmatch(
            r"/results/([0-9a-f]{32})/(archive\.zip|downlink\.zip|"
            r"visualization/(?:rgb|preview|mean_spectrum|channels/channel_\d{2,3})\.png|"
            r"mahalanobis/(?:mahalanobis_(?:distance|anomalies_red)|mask)\.png|"
            rf"(?:{SCORE_DIRS})/(?:score|anomalies|mask)\.png|"
            r"filtered/(?:threshold_anomalies|anomalies|threshold_mask|mask)\.png|"
            r"ground_truth\.png)", path)
        if not match:
            return self.send_error(404)
        key, name = match.groups()
        with self.results_lock:
            self.serve_result(key, name)

    def serve_result(self, key, name):
        folder = self.root / key
        if not folder.is_dir():
            return self.send_error(404)
        if name == "downlink.zip":
            return self.file(folder / name, "application/zip", "hyperspectral-downlink.zip")
        if name == "archive.zip":
            archive = folder / name
            if not archive.exists():
                partial_archive = archive.with_suffix(".tmp")
                with ZipFile(partial_archive, "w", ZIP_DEFLATED, compresslevel=1) as bundle:
                    for entry in sorted((folder / "output").rglob("*")):
                        if entry.is_file():
                            bundle.write(entry, entry.relative_to(folder / "output"))
                partial_archive.replace(archive)
            return self.file(archive, "application/zip", "rww-results.zip")
        self.file(folder / "output" / name, "image/png")

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path not in ("/analyze", "/filter-mask", "/spatial", "/downlink-export", "/ground-viewer/open", "/mat-preview"):
            return self.send_error(404)
        # Пользовательский заголовок разрешает запуск только со страницы приложения.
        local_hosts = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
        if self.server.server_port == 80:
            local_hosts.update(("127.0.0.1", "localhost"))
        if self.headers.get("Host") not in local_hosts or self.headers.get("X-RWW-Client") != "web":
            return self.json(403, {"error": "Откройте страницу приложения"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.json(400, {"error": "Некорректный размер запроса"})
        if size < 0:
            return self.json(400, {"error": "Размер запроса не может быть отрицательным"})
        with self.results_lock:
            if url.path == "/ground-viewer/open":
                if not size:
                    return self.json(400, {"error": "Загрузите ZIP-пакет передачи"})
                self.process_ground_viewer(self.rfile.read(size))
            elif url.path == "/mat-preview":
                self.process_mat_preview(url, size)
            elif url.path == "/downlink-export":
                if size:
                    return self.json(400, {"error": "Экспорт использует сохранённый результат; тело запроса не требуется"})
                self.process_downlink(url)
            elif url.path == "/filter-mask":
                if size:
                    return self.json(400, {"error": "Для фильтрации повторная загрузка файла не нужна"})
                self.process_mask(url)
            else:
                self.process_upload(url, size)

    def process_mask(self, url):
        args = parse_qs(url.query, keep_blank_values=True)
        key = args.get("result", [""])[0]
        if not re.fullmatch(r"[0-9a-f]{32}", key):
            return self.json(400, {"error": "Некорректный идентификатор результата"})
        folder = self.root / key
        if not (folder / "result.json").is_file():
            return self.json(404, {"error": "Результат удалён или сервер перезапущен. Повторите анализ."})
        try:
            def value(name, default):
                return args.get(name, [str(default)])[0]
            geometry = value("geometry", 0)
            if geometry not in ("0", "1"):
                raise ValueError("Проверьте переключатель геометрической фильтрации")
            config = MaskFilterConfig(
                closing_radius=int(value("closing_radius", 0)), geometry=geometry == "1",
                min_area=int(value("min_area", 1)), max_area=int(value("max_area", 0)),
                max_length=int(value("max_length", 0)), max_elongation=float(value("max_elongation", 0)),
                min_extent=float(value("min_extent", 0)), connectivity=int(value("connectivity", 8)))
            original = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            math_name = "mahalanobis" if original["method"] == "global_rx" else original["method"]
            output = folder / "output"
            distance = np.load(output / math_name / "distance_map.npy", allow_pickle=False, mmap_mode="r")
            percentile = float(value("percentile", original["parameters"]["percentile"]))
            threshold = calculate_percentile_threshold(distance, percentile)
            valid = np.isfinite(distance)
            raw = valid & (distance > threshold)
            mask, summary, regions = filter_mask(raw, config, valid=valid)
            del distance
            threshold_parameters = {"percentile": percentile, "value": threshold}
            with Image.open(output / "visualization/mean_spectrum.png") as image:
                base = np.asarray(image, dtype=np.float32) / 255
            calculation = {k: v for k, v in original["parameters"].items() if k not in ("percentile", "threshold")}
            parameters = {"calculation": calculation, "threshold": threshold_parameters, "filters": config.to_dict(),
                          "order": ["threshold", "closing", "valid_pixels", "geometry"], "summary": summary}
            if original.get("spatial"):
                spatial = original["spatial"]
                gsd = spatial["target_gsd_m"]
                area = spatial["pixel_area_m2"]
                parameters["physical_scale"] = {
                    "pixel_area_m2": area,
                    "min_area_m2": config.min_area * area if config.geometry else None,
                    "max_area_m2": config.max_area * area if config.geometry and config.max_area else None,
                    "max_length_m": config.max_length * gsd if config.geometry and config.max_length else None,
                    "closing_side_m": (2 * config.closing_radius + 1) * gsd,
                }
            # Сначала готовим все файлы. Сбой расчёта не уничтожает предыдущий вариант.
            with TemporaryDirectory(prefix="mask-", dir=folder) as temp:
                prepared = Path(temp) / "filtered"
                prepared.mkdir()
                np.save(prepared / "threshold_mask.npy", raw)
                np.save(prepared / "anomaly_mask.npy", mask)
                save_mask_layer(raw, prepared / "threshold_mask.png")
                save_mask_layer(mask, prepared / "mask.png")
                initial = np.load(output / math_name / "anomaly_mask.npy", allow_pickle=False)
                if np.array_equal(raw, initial):
                    shutil.copyfile(output / original["layers"]["mask"], prepared / "threshold_anomalies.png")
                else:
                    save_rgb_image(highlight_anomalies(base, raw), prepared / "threshold_anomalies.png")
                if np.array_equal(mask, raw):
                    shutil.copyfile(prepared / "threshold_anomalies.png", prepared / "anomalies.png")
                else:
                    save_rgb_image(highlight_anomalies(base, mask), prepared / "anomalies.png")
                save_regions(regions, prepared / "components.csv")
                (prepared / "parameters.json").write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")
                target, backup = output / "filtered", Path(temp) / "previous"
                if target.exists():
                    target.replace(backup)
                try:
                    prepared.replace(target)
                except OSError:
                    if backup.exists():
                        backup.replace(target)
                    raise
            (folder / "archive.zip").unlink(missing_ok=True)
            (folder / "downlink.zip").unlink(missing_ok=True)
            shutil.rmtree(folder / "downlink", ignore_errors=True)
        except ValueError as error:
            return self.json(400, {"error": str(error)})
        except OSError as error:
            self.log_error("Ошибка фильтрации: %s", error)
            return self.json(500, {"error": "Не удалось сохранить обработанную маску"})
        version = secrets.token_hex(8)
        self.json(200, {"method": original["method"], "image": "filtered/anomalies.png?v=" + version,
                        "raw_image": "filtered/threshold_anomalies.png?v=" + version,
                        "overlay": "filtered/mask.png?v=" + version,
                        "raw_overlay": "filtered/threshold_mask.png?v=" + version,
                        "threshold": threshold_parameters, "summary": summary, "parameters": config.to_dict()})

    def process_downlink(self, url):
        args = parse_qs(url.query, keep_blank_values=True)
        key = args.get("result", [""])[0]
        if not re.fullmatch(r"[0-9a-f]{32}", key):
            return self.json(400, {"error": "Некорректный идентификатор результата"})
        folder = self.root / key
        result_path = folder / "result.json"
        if not result_path.is_file():
            return self.json(404, {"error": "Результат анализа не найден. Повторите анализ."})
        try:
            original = json.loads(result_path.read_text(encoding="utf-8"))
            input_format = original.get("input_format", "rww")
            source = folder / ("input.mat" if input_format == "mat" else "input.rww")
            if not source.is_file():
                return self.json(409, {"error": "Исходный файл больше недоступен. Повторите анализ в обновлённой версии приложения."})
            margin = int(args.get("margin", ["8"])[0])
            if not 0 <= margin <= 64:
                raise ValueError("Ширина фонового контекста должна быть от 0 до 64 пикселей")
            input_config = original["input_config"]
            if input_format == "mat":
                config = MATConfig(
                    variable=input_config["variable"],
                    axis_order=input_config.get("axis_order", "auto"),
                    y_size=int(input_config["y_size"]),
                    x_size=int(input_config["x_size"]),
                    k_size=int(input_config["k_size"]),
                    dtype=np.dtype(input_config["dtype"]),
                    ground_truth_variable=input_config.get("ground_truth_variable"),
                )
            else:
                config = RWWConfig(
                    header_size=int(input_config["header_size"]),
                    x_size=int(input_config["x_size"]),
                    k_size=int(input_config["k_size"]),
                    dtype=np.dtype(input_config["dtype"]),
                    packed12=bool(input_config["packed12"]),
                )
            cube = load_rww_cube(source, config)
            spatial_parameters = original.get("spatial_parameters")
            if spatial_parameters:
                cube, _ = resample_cube(cube, *spatial_parameters)
            method = original["method"]
            math_name = "mahalanobis" if method == "global_rx" else method
            output = folder / "output"
            filtered_mask = output / "filtered" / "anomaly_mask.npy"
            if filtered_mask.is_file():
                mask = np.load(filtered_mask, allow_pickle=False)
                mask_source = "filtered"
                filter_parameters = json.loads((output / "filtered" / "parameters.json").read_text(encoding="utf-8"))
            else:
                mask = np.load(output / math_name / "anomaly_mask.npy", allow_pickle=False)
                mask_source = "threshold"
                filter_parameters = None
            score_map = np.load(output / math_name / "distance_map.npy", allow_pickle=False, mmap_mode="r")
            connectivity = int((filter_parameters or {}).get("filters", {}).get("connectivity", 8))
            metadata = {
                "method": method,
                "label": original.get("label"),
                "parameters": original.get("parameters", {}),
                "mask_source": mask_source,
                "mask_parameters": filter_parameters,
                "spatial": original.get("spatial"),
                "input_config": input_config,
                "encoding": original.get("encoding"),
                "bits_per_sample": original.get("bits_per_sample"),
                "input_format": input_format,
            }
            stats = build_downlink_package(
                cube, mask, output / "visualization" / "rgb.png", folder / "downlink",
                metadata=metadata, score_map=score_map, context_margin=margin,
                connectivity=connectivity, source_file_bytes=original.get("source_file_bytes"),
            )
        except (KeyError, TypeError, ValueError, OSError, MemoryError, np.linalg.LinAlgError) as error:
            if isinstance(error, ValueError):
                return self.json(400, {"error": str(error)})
            self.log_error("Ошибка формирования пакета передачи: %s", error)
            return self.json(500, {"error": "Не удалось сформировать пакет передачи"})
        self.json(200, {
            "download_url": f"/results/{key}/downlink.zip",
            "viewer_url": "/ground-viewer",
            "package_bytes": stats["package_bytes"],
            "package_uncompressed_bytes": stats["package_uncompressed_bytes"],
            "source_file_bytes": stats["source_file_bytes"],
            "reduction_percent": stats["reduction_percent"],
            "mask_pixels": stats["mask_pixels"],
            "candidate_count": stats["candidate_count"],
            "spectral_samples": stats["spectral_samples"],
            "spectral_channels": stats["spectral_channels"],
            "context_margin": stats["context_margin"],
            "mask_source": mask_source,
        })

    def process_ground_viewer(self, data):
        key = secrets.token_hex(16)
        root = self.root / "ground"
        root.mkdir(exist_ok=True)
        destination = root / key
        try:
            package = extract_downlink_archive(data, destination)
        except (ValueError, OSError) as error:
            shutil.rmtree(destination, ignore_errors=True)
            return self.json(400, {"error": str(error)})
        previous = sorted((p for p in root.iterdir() if p != destination),
                          key=lambda p: p.stat().st_mtime, reverse=True)
        for old in previous[2:]:
            shutil.rmtree(old, ignore_errors=True)
        manifest = package["manifest"]
        self.json(200, {
            "package_id": key,
            "manifest": manifest,
            "candidates": package["candidates"],
            "assets": {name: f"/ground/{key}/{name}.png" for name in ("quicklook", "mask", "overlay")},
            "candidate_spectrum_base": f"/ground/{key}/candidate/",
        })

    def process_mat_preview(self, url, size):
        if not size:
            return self.json(400, {"error": "Выберите непустой MAT-файл"})
        args = parse_qs(url.query, keep_blank_values=True)
        variable = args.get("mat_variable", [None])[0] or None
        axis_order = args.get("mat_axis_order", ["yxk"])[0]
        try:
            with TemporaryDirectory(prefix="mat-preview-", dir=self.root) as temp:
                source = Path(temp) / "preview.mat"
                with source.open("wb") as stream:
                    remaining = size
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024**2))
                        if not chunk:
                            raise ValueError("MAT-файл загружен не полностью")
                        stream.write(chunk)
                        remaining -= len(chunk)
                data = read_mat_cube(source, variable=variable, axis_order=axis_order)
                cube = np.ascontiguousarray(data.cube, dtype="<f4")
                config = data.config
                meta = {
                    "input_format": "mat",
                    "x": config.x_size,
                    "y": config.y_size,
                    "k": config.k_size,
                    "bits_per_sample": config.bits_per_sample,
                    "packed12": False,
                    "floatCube": True,
                    "dtype": np.dtype(config.dtype).str,
                    "variable": config.variable,
                    "axis_order": config.axis_order,
                    "ground_truth_available": data.ground_truth is not None,
                    "ground_truth_variable": config.ground_truth_variable,
                    "rgb": rgb_indices(config.k_size, 490, 1000),
                    "compute": compute_info(),
                    "preview": None,
                }
                self.headers_for(200, "application/octet-stream", cube.nbytes,
                                 extra={"X-MAT-Meta": json.dumps(meta, ensure_ascii=True)})
                try:
                    self.wfile.write(memoryview(cube).cast("B"))
                except (BrokenPipeError, ConnectionResetError):
                    pass
        except ValueError as error:
            return self.json(400, {"error": str(error)})
        except (OSError, MemoryError) as error:
            self.log_error("Ошибка чтения MAT: %s", error)
            return self.json(500, {"error": "Не удалось прочитать MATLAB MAT-файл"})

    def process_upload(self, url, size):
        key = secrets.token_hex(16)
        folder = self.root / key
        folder.mkdir()
        args = parse_qs(url.query, keep_blank_values=True)
        file_format = args.get("format", ["rww"])[0].lower()
        if file_format not in ("rww", "mat"):
            shutil.rmtree(folder, ignore_errors=True)
            return self.json(400, {"error": "Поддерживаются форматы RWW и MATLAB MAT"})
        source = folder / ("input.mat" if file_format == "mat" else "input.rww")
        mat_data = None
        try:
            with source.open("wb") as stream:
                remaining = size
                while remaining:
                    chunk = self.rfile.read(min(remaining, 1024**2))
                    if not chunk:
                        raise ValueError("Файл загружен не полностью")
                    stream.write(chunk)
                    remaining -= len(chunk)
            if file_format == "mat":
                variable = args.get("mat_variable", [None])[0] or None
                axis_order = args.get("mat_axis_order", ["auto"])[0]
                mat_data = read_mat_cube(source, variable=variable, axis_order=axis_order)
                config, params = read_parameters(url.query, size, mat_config=mat_data.config)
            else:
                with source.open("rb") as stream:
                    config, params = read_parameters(url.query, size, stream.read(32))
            if url.path == "/spatial":
                if "spatial" not in params:
                    raise ValueError("Укажите параметры пространственного укрупнения")
                source_cube = mat_data.cube if mat_data is not None else load_rww_cube(source, config)
                cube, plan = resample_cube(source_cube, *params["spatial"])
                cube = np.ascontiguousarray(cube, dtype="<f4")
                # Отдельный предпросмотр не занимает место среди трёх результатов анализа.
                shutil.rmtree(folder)
                try:
                    self.headers_for(200, "application/octet-stream", cube.nbytes,
                                     extra={"X-RWW-Spatial": json.dumps(plan, ensure_ascii=True)})
                    self.wfile.write(memoryview(cube).cast("B"))
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            result = analyze_rww(
                source, folder / "output", config,
                cube_override=mat_data.cube if mat_data is not None else None,
                **params,
            )
            result["bits_per_sample"] = config.bits_per_sample
            result["encoding"] = "MAT" if file_format == "mat" else ("RAW12" if config.packed12 else "RAW8")
            result["input_format"] = file_format
            result["preview"] = params.get("preview")
            result["source_file_bytes"] = size
            if file_format == "mat":
                result["input_config"] = {
                    "format": "mat",
                    "variable": config.variable,
                    "axis_order": config.axis_order,
                    "y_size": config.y_size,
                    "x_size": config.x_size,
                    "k_size": config.k_size,
                    "dtype": np.dtype(config.dtype).str,
                    "ground_truth_variable": config.ground_truth_variable,
                }
                if mat_data.ground_truth is not None:
                    labels = np.asarray(mat_data.ground_truth)
                    np.save(folder / "output" / "ground_truth.npy", labels)
                    positive = np.isfinite(labels) & (labels != 0) if labels.dtype.kind == "f" else labels != 0
                    result["ground_truth"] = {
                        "available": True,
                        "variable": config.ground_truth_variable,
                        "shape_yx": list(labels.shape),
                        "positive_pixels": int(np.count_nonzero(positive)),
                        "image": None,
                    }
                    # Эталонное наложение показываем только в исходной геометрии.
                    if not params.get("spatial"):
                        np.save(folder / "output" / "ground_truth_active.npy", positive)
                        Image.fromarray(positive.astype(np.uint8) * 255).save(folder / "output" / "ground_truth.png")
                        result["ground_truth"]["image"] = "ground_truth.png"
            else:
                result["input_config"] = {
                    "format": "rww",
                    "header_size": config.header_size,
                    "x_size": config.x_size,
                    "k_size": config.k_size,
                    "dtype": np.dtype(config.dtype).str,
                    "packed12": config.packed12,
                }
            result["spatial_parameters"] = list(params["spatial"]) if params.get("spatial") else None
            result["base"] = f"/results/{key}/"
            (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        except (ValueError, OSError, MemoryError, np.linalg.LinAlgError) as error:
            shutil.rmtree(folder, ignore_errors=True)
            if isinstance(error, ValueError):
                return self.json(400, {"error": str(error)})
            self.log_error("Ошибка обработки: %s", error)
            return self.json(500, {"error": "Не удалось завершить обработку файла"})
        previous = sorted((p for p in self.root.iterdir()
                           if p != folder and p.is_dir() and (p / "result.json").is_file()),
                          key=lambda p: p.stat().st_mtime, reverse=True)
        for old in previous[KEEP_RESULTS - 1:]:
            shutil.rmtree(old)
        result["retained"] = [folder.name] + [p.name for p in previous[:KEEP_RESULTS - 1]]
        self.json(HTTPStatus.OK, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="rww-") as root:
        handler = partial(Handler, root=Path(root))
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Откройте http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
