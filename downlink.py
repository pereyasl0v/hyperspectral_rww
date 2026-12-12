"""Формирование и проверка пакетов передачи гиперспектральных кандидатов."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
from PIL import Image

from mask_filters import label_mask_components

SCHEMA = "hyperspectral-rww-downlink/1.0"
PACKET_FILES = {
    "manifest.json", "README.txt", "quicklook.png", "mask.png", "overlay.png",
    "mask.bin", "candidates.csv", "spectra.npz",
}
MAX_PACKET_UNCOMPRESSED = 512 * 1024**2
MAX_SPECTRAL_BYTES = 220 * 1024**2
MAX_CANDIDATES = 10_000


def _candidate_records(cube, mask, labels, score_map, margin):
    """Собрать спектры пикселей маски и средний спектр локального фонового кольца."""
    y_coords, x_coords = np.nonzero(mask)
    pixel_ids = labels[y_coords, x_coords].astype(np.int32, copy=False)
    pixel_spectra = np.ascontiguousarray(cube[y_coords, x_coords, :])
    candidate_ids = np.unique(pixel_ids)
    order = np.argsort(pixel_ids, kind="stable")
    sorted_ids = pixel_ids[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1, len(sorted_ids)]

    object_means = []
    background_means = []
    background_counts = []
    records = []
    height, width, channels = cube.shape

    for index, candidate_id in enumerate(candidate_ids):
        start, stop = int(boundaries[index]), int(boundaries[index + 1])
        selected = order[start:stop]
        ys, xs = y_coords[selected], x_coords[selected]
        spectra = pixel_spectra[selected]
        object_mean = spectra.mean(axis=0, dtype=np.float64)
        object_means.append(object_mean)

        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        cy0, cy1 = max(0, y0 - margin), min(height, y1 + margin)
        cx0, cx1 = max(0, x0 - margin), min(width, x1 + margin)
        background = np.empty((0, channels), dtype=cube.dtype)
        if margin:
            ring = np.ones((cy1 - cy0, cx1 - cx0), dtype=bool)
            ring[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = False
            ring &= ~mask[cy0:cy1, cx0:cx1]
            context = cube[cy0:cy1, cx0:cx1, :]
            background = context[ring]
        if background.size:
            background_mean = background.mean(axis=0, dtype=np.float64)
        else:
            background_mean = np.full(channels, np.nan, dtype=np.float64)
        background_means.append(background_mean)
        background_counts.append(int(len(background)))

        score_values = score_map[ys, xs] if score_map is not None else np.empty(0)
        finite_scores = score_values[np.isfinite(score_values)]
        records.append({
            "candidate_id": int(candidate_id),
            "pixel_count": int(len(selected)),
            "x": x0,
            "y": y0,
            "width": x1 - x0,
            "height": y1 - y0,
            "centroid_x": float(xs.mean()),
            "centroid_y": float(ys.mean()),
            "score_mean": float(finite_scores.mean()) if finite_scores.size else None,
            "score_max": float(finite_scores.max()) if finite_scores.size else None,
            "background_pixel_count": int(len(background)),
        })

    return (y_coords.astype(np.int32), x_coords.astype(np.int32), pixel_ids,
            pixel_spectra, candidate_ids.astype(np.int32),
            np.asarray(object_means, dtype=np.float64).reshape(-1, channels),
            np.asarray(background_means, dtype=np.float64).reshape(-1, channels),
            np.asarray(background_counts, dtype=np.int32), records)


def build_downlink_package(
    cube: np.ndarray,
    mask: np.ndarray,
    quicklook_path: str | Path,
    destination: str | Path,
    *,
    metadata: dict | None = None,
    score_map: np.ndarray | None = None,
    context_margin: int = 8,
    connectivity: int = 8,
    source_file_bytes: int | None = None,
    wavelength_min_nm: float = 490.0,
    wavelength_max_nm: float = 1000.0,
) -> dict:
    """Создать пакет: quicklook, маска, спектры маскированных пикселей и фон.

    Спектры объектов передаются без усреднения для каждого пикселя маски.
    Для локального контекста передаётся средний спектр фонового кольца каждого
    связного кандидата; исходный полный куб в пакет не включается.
    """
    cube = np.asarray(cube)
    mask = np.asarray(mask, dtype=bool)
    if cube.ndim != 3 or not cube.size:
        raise ValueError("Гиперспектральный куб должен иметь форму [Y, X, K]")
    if mask.shape != cube.shape[:2]:
        raise ValueError("Размер маски не совпадает с пространственными размерами куба")
    if not (2 <= cube.shape[2] <= 512):
        raise ValueError("Число спектральных каналов должно быть от 2 до 512")
    if not isinstance(context_margin, int) or not 0 <= context_margin <= 64:
        raise ValueError("Ширина фонового контекста должна быть от 0 до 64 пикселей")
    if connectivity not in (4, 8):
        raise ValueError("Связность кандидатов должна быть 4 или 8")
    if score_map is not None and np.shape(score_map) != mask.shape:
        raise ValueError("Размер карты оценок не совпадает с маской")
    if not np.issubdtype(cube.dtype, np.number):
        raise ValueError("Спектральный куб должен содержать числовые отсчёты")
    if np.issubdtype(cube.dtype, np.floating):
        for row in range(0, cube.shape[0], 128):
            if not np.isfinite(cube[row:row + 128]).all():
                raise ValueError("Куб содержит неопределённые спектральные отсчёты")
    mask_pixels = int(mask.sum())
    estimated_spectral_bytes = mask_pixels * cube.shape[2] * cube.dtype.itemsize
    if estimated_spectral_bytes > MAX_SPECTRAL_BYTES:
        raise ValueError(
            f"Спектры маски займут около {estimated_spectral_bytes / 1024**2:.1f} МиБ. "
            "Лимит экспорта — 220 МиБ; уменьшите маску геометрическими фильтрами или порогом."
        )

    quicklook_path = Path(quicklook_path)
    if not quicklook_path.is_file():
        raise ValueError("Не найден RGB-предпросмотр исходной сцены")
    destination = Path(destination)
    archive_path = destination.with_suffix(".zip")
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)

    height, width, channels = cube.shape
    labels = label_mask_components(mask, connectivity=connectivity)
    component_count = int(labels.max())
    if component_count > MAX_CANDIDATES:
        raise ValueError(
            f"Найдено {component_count} отдельных кандидатов; лимит пакета — {MAX_CANDIDATES}. "
            "Увеличьте порог или примените геометрическую фильтрацию маски."
        )
    (ys, xs, pixel_ids, pixel_spectra, candidate_ids, object_means,
     background_means, background_counts, records) = _candidate_records(
        cube, mask, labels, None if score_map is None else np.asarray(score_map), context_margin
    )

    with Image.open(quicklook_path) as image:
        quicklook = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if quicklook.shape[:2] != mask.shape:
        raise ValueError("Размер RGB-предпросмотра не совпадает с маской")
    overlay = quicklook.copy()
    if mask.any():
        red = np.array([255, 40, 40], dtype=np.float32)
        overlay[mask] = np.rint(0.35 * quicklook[mask] + 0.65 * red).astype(np.uint8)

    Image.fromarray(quicklook, mode="RGB").save(destination / "quicklook.png", optimize=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(destination / "mask.png", optimize=True)
    Image.fromarray(overlay, mode="RGB").save(destination / "overlay.png", optimize=True)
    (destination / "mask.bin").write_bytes(np.packbits(mask.ravel(), bitorder="little").tobytes())

    wavelengths = np.linspace(wavelength_min_nm, wavelength_max_nm, channels, dtype=np.float32)
    np.savez_compressed(
        destination / "spectra.npz",
        coordinates_yx=np.column_stack((ys, xs)).astype(np.int32),
        candidate_ids_per_pixel=pixel_ids,
        pixel_spectra=pixel_spectra,
        candidate_ids=candidate_ids,
        object_mean_spectra=object_means,
        background_mean_spectra=background_means,
        background_pixel_counts=background_counts,
        wavelengths_nm=wavelengths,
    )

    fields = ["candidate_id", "pixel_count", "x", "y", "width", "height",
              "centroid_x", "centroid_y", "score_mean", "score_max", "background_pixel_count"]
    with (destination / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    (destination / "README.txt").write_text(
        "Гиперспектральный пакет передачи RWW\n"
        "Откройте пакет в наземном просмотрщике /ground-viewer.\n"
        "quicklook.png — RGB-предпросмотр; mask.png и mask.bin — маска;\n"
        "overlay.png — RGB с выделенными кандидатами; candidates.csv — компоненты;\n"
        "spectra.npz — исходные спектры пикселей маски и средние спектры локального фона;\n"
        "manifest.json — геометрия, метод, параметры и описание форматов.\n"
        "Полный исходный гиперспектральный куб в пакет не включён.\n",
        encoding="utf-8",
    )

    packet_metadata = dict(metadata or {})
    files = {path.name: path.stat().st_size for path in destination.iterdir() if path.is_file()}
    source_bytes = int(source_file_bytes) if source_file_bytes is not None else None
    uncompressed_bytes = sum(files.values())
    manifest = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scene": {"height": height, "width": width, "spectral_channels": channels,
                  "cube_dtype": str(cube.dtype), "coordinate_order": "y,x; zero-based"},
        "detection": packet_metadata,
        "mask": {"encoding": "row-major packed bits, little bit order", "file": "mask.bin",
                 "image": "mask.png", "pixels": int(mask.sum()),
                 "fraction": float(mask.mean()), "components": len(records),
                 "component_connectivity": connectivity},
        "spectra": {"file": "spectra.npz", "pixel_spectra_count": int(len(pixel_spectra)),
                    "dtype": str(pixel_spectra.dtype), "context_margin_pixels": context_margin,
                    "background": "mean spectrum of the unmasked outer bbox ring per candidate",
                    "wavelength_model": "linear_assumption", "wavelength_min_nm": wavelength_min_nm,
                    "wavelength_max_nm": wavelength_max_nm},
        "source_file_bytes": source_bytes,
        "active_cube_bytes": int(cube.nbytes),
        "payload_files_uncompressed_bytes": int(uncompressed_bytes),
        "manifest_size_excluded_from_files": True,
        "files": files,
        "quicklook": "quicklook.png",
        "overlay": "overlay.png",
        "candidates": "candidates.csv",
        "notes": [
            "The original full hyperspectral cube is not included.",
            "Pixel spectra are transmitted for every pixel selected by the final mask.",
            "Background spectra are per-candidate means from the unmasked outer bounding-box ring.",
            "Wavelengths are an assumed linear 490–1000 nm mapping, not instrument calibration data.",
        ],
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    archive_path.unlink(missing_ok=True)
    with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(destination.iterdir()):
            archive.write(path, path.name)
    package_bytes = archive_path.stat().st_size
    if package_bytes > 256 * 1024**2:
        archive_path.unlink(missing_ok=True)
        raise ValueError("Сжатый пакет превышает лимит 256 МиБ для приёма наземным сегментом. Уменьшите маску.")
    reduction = None if not source_bytes else 100.0 * (1.0 - package_bytes / source_bytes)
    return {
        "archive": archive_path,
        "directory": destination,
        "package_bytes": package_bytes,
        "package_uncompressed_bytes": uncompressed_bytes + (destination / "manifest.json").stat().st_size,
        "source_file_bytes": source_bytes,
        "reduction_percent": reduction,
        "mask_pixels": int(mask.sum()),
        "candidate_count": len(records),
        "spectral_samples": int(len(pixel_spectra)),
        "spectral_channels": channels,
        "context_margin": context_margin,
    }


def _candidate_rows(package_dir: Path) -> list[dict]:
    with (package_dir / "candidates.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    integer_fields = ("candidate_id", "pixel_count", "x", "y", "width", "height", "background_pixel_count")
    float_fields = ("centroid_x", "centroid_y", "score_mean", "score_max")
    for row in rows:
        for field in integer_fields:
            row[field] = int(row[field])
        for field in float_fields:
            row[field] = float(row[field]) if row[field] else None
    return rows


def extract_downlink_archive(data: bytes, destination: str | Path) -> dict:
    """Проверить ZIP-пакет и безопасно извлечь только известные файлы."""
    if not data or len(data) > 256 * 1024**2:
        raise ValueError("ZIP-пакет пуст или превышает лимит 256 МиБ")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)) or set(names) != PACKET_FILES:
                raise ValueError("Структура ZIP не соответствует формату пакета передачи")
            if any(Path(name).name != name or name in (".", "..") for name in names):
                raise ValueError("ZIP содержит недопустимые пути")
            if sum(info.file_size for info in infos) > MAX_PACKET_UNCOMPRESSED:
                raise ValueError("Распакованный пакет превышает лимит 512 МиБ")
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Повреждён файл внутри ZIP: {bad}")
            for name in PACKET_FILES:
                (destination / name).write_bytes(archive.read(name))
    except BadZipFile:
        raise ValueError("Файл не является корректным ZIP-пакетом") from None

    try:
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != SCHEMA:
            raise ValueError("Неподдерживаемая версия формата пакета")
        scene = manifest["scene"]
        height, width, channels = (int(scene[key]) for key in ("height", "width", "spectral_channels"))
        if not (1 <= height <= 65535 and 1 <= width <= 16384 and 2 <= channels <= 512
                and height * width <= 4_000_000):
            raise ValueError("Недопустимая геометрия сцены в манифесте")
        mask_bytes = (height * width + 7) // 8
        packed = (destination / "mask.bin").read_bytes()
        if len(packed) != mask_bytes:
            raise ValueError("Размер бинарной маски не соответствует геометрии сцены")
        mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[:height * width]
        if int(mask.sum()) != int(manifest["mask"]["pixels"]):
            raise ValueError("Число пикселей маски не совпадает с манифестом")
        for image_name in ("quicklook.png", "mask.png", "overlay.png"):
            with Image.open(destination / image_name) as image:
                if image.size != (width, height):
                    raise ValueError(f"Размер {image_name} не совпадает с геометрией сцены")
        with np.load(destination / "spectra.npz", allow_pickle=False) as spectra:
            required = {"coordinates_yx", "candidate_ids_per_pixel", "pixel_spectra", "candidate_ids",
                        "object_mean_spectra", "background_mean_spectra", "background_pixel_counts", "wavelengths_nm"}
            if not required.issubset(spectra.files):
                raise ValueError("В spectra.npz отсутствуют обязательные массивы")
            count = int(manifest["spectra"]["pixel_spectra_count"])
            if spectra["coordinates_yx"].shape != (count, 2) or spectra["candidate_ids_per_pixel"].shape != (count,):
                raise ValueError("Координаты и идентификаторы спектров имеют неверную форму")
            if spectra["pixel_spectra"].shape != (count, channels):
                raise ValueError("Массив пиксельных спектров имеет неверную форму")
            coordinates = spectra["coordinates_yx"]
            if count != int(mask.sum()) or not np.array_equal(coordinates, np.argwhere(mask.reshape(height, width))):
                raise ValueError("Координаты спектров не соответствуют бинарной маске")
            candidate_count = len(spectra["candidate_ids"])
            if spectra["candidate_ids_per_pixel"].shape != (count,):
                raise ValueError("Идентификаторы кандидатов имеют неверную форму")
            if spectra["background_pixel_counts"].shape != (candidate_count,):
                raise ValueError("Число фоновых пикселей имеет неверную форму")
            if spectra["wavelengths_nm"].shape != (channels,):
                raise ValueError("Число длин волн не совпадает с числом каналов")
            if not set(np.unique(spectra["candidate_ids_per_pixel"]).tolist()).issubset(set(spectra["candidate_ids"].tolist())):
                raise ValueError("Идентификаторы пикселей ссылаются на неизвестные кандидаты")
            if spectra["object_mean_spectra"].shape != (candidate_count, channels):
                raise ValueError("Средние спектры кандидатов имеют неверную форму")
            if spectra["background_mean_spectra"].shape != (candidate_count, channels):
                raise ValueError("Средние спектры фона имеют неверную форму")
        candidates = _candidate_rows(destination)
        if len(candidates) != int(manifest["mask"]["components"]):
            raise ValueError("Число кандидатов не совпадает с манифестом")
        with np.load(destination / "spectra.npz", allow_pickle=False) as spectra:
            if [row["candidate_id"] for row in candidates] != spectra["candidate_ids"].astype(int).tolist():
                raise ValueError("Список кандидатов не совпадает со спектральным архивом")
    except (KeyError, TypeError, OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Не удалось проверить пакет передачи: {error}") from None
    return {"manifest": manifest, "candidates": candidates}


def candidate_spectrum(package_dir: str | Path, candidate_id: int) -> dict:
    """Вернуть средний спектр кандидата и его локального фонового кольца."""
    package_dir = Path(package_dir)
    with np.load(package_dir / "spectra.npz", allow_pickle=False) as spectra:
        ids = spectra["candidate_ids"]
        positions = np.flatnonzero(ids == int(candidate_id))
        if not len(positions):
            raise KeyError(candidate_id)
        index = int(positions[0])
        return {
            "candidate_id": int(candidate_id),
            "wavelengths_nm": spectra["wavelengths_nm"].astype(float).tolist(),
            "object_mean_spectrum": [float(v) if np.isfinite(v) else None for v in spectra["object_mean_spectra"][index]],
            "background_mean_spectrum": [float(v) if np.isfinite(v) else None for v in spectra["background_mean_spectra"][index]],
            "background_pixel_count": int(spectra["background_pixel_counts"][index]),
        }
