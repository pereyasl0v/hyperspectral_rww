"""Общий конвейер анализа RWW и точка входа для пакетного запуска."""

from pathlib import Path
from time import perf_counter
import json

import numpy as np

from cube_builder import frames_to_cube
from frame_splitter import split_frames
from mahalanobis.anomaly_mask import create_anomaly_mask
from mahalanobis.covariance import calculate_covariance_matrix
from mahalanobis.distance import calculate_mahalanobis_distance_map
from mahalanobis.distance_visualization import stretch_distance_map
from mahalanobis.image_saver import save_anomaly_overlay, save_distance_map, save_mask_layer
from mahalanobis.mean_spectrum import calculate_mean_spectrum
from mahalanobis.overlay import highlight_anomalies
from rww_reader import RWWConfig, read_rww
from mat_reader import MATConfig, read_mat_cube
from spectral_methods import local_rx_map, spectral_angle_map
from local_contrast import CONTRASTS, CONTROLS, contrast_map, uses_window, validate_method
from compute_backend import cpu_worker_count
from spatial_resampling import resample_cube
from visualization.image_saver import save_grayscale_image
from visualization.rgb_builder import build_rgb_image
from visualization.rgb_image_saver import save_rgb_image
from visualization.robust_normalizer import robust_normalize_image

INPUT_FILE = Path("data/input/file.rww")
OUTPUT_DIR = Path("data/output")
LOWER_PERCENTILE = 1.0
UPPER_PERCENTILE = 98.0
ANOMALY_PERCENTILE = 98.0


def load_rww_cube(path, config=None):
    """Единое декодирование RWW или MATLAB MAT в кубе [Y, X, K]."""
    path = Path(path)
    if path.suffix.lower() == ".mat":
        variable = getattr(config, "variable", None)
        axis_order = getattr(config, "axis_order", "yxk")
        return read_mat_cube(path, variable=variable, axis_order=axis_order).cube
    rww = read_rww(path, config)
    config = rww.config
    frames = split_frames(rww.payload, config.x_size, config.k_size)
    del rww
    return frames_to_cube(frames, config.x_size, config.k_size)


def analyze_rww(path: Path, output: Path, config: RWWConfig | MATConfig | None = None, *,
                cube_override: np.ndarray | None = None,
                lower: float = LOWER_PERCENTILE, upper: float = UPPER_PERCENTILE,
                anomaly: float = ANOMALY_PERCENTILE,
                preview: tuple[int, int, int] | None = None,
                method: str = "global_rx", inner: int = 5, outer: int = 21,
                components: int = 8, bands: int = 12, reference: str = "local",
                pixel: tuple[int, int] | None = None,
                spatial: tuple[float, float, float, float] | None = None,
                backend: str = "auto", workers: int | None = None) -> dict:
    """Рассчитать изображения и массивы в указанном каталоге."""
    if not 0 <= lower < upper <= 100 or not 0 < anomaly < 100:
        raise ValueError("Проверьте границы процентилей")
    validate_method(method, reference, inner, outer, bands)
    cube = np.asarray(cube_override) if cube_override is not None else load_rww_cube(path, config)
    spatial_metadata = None
    if spatial is not None:
        cube, spatial_metadata = resample_cube(cube, *spatial)
    y, x, k = cube.shape

    visual = output / "visualization"
    math_dir = output / ("mahalanobis" if method == "global_rx" else method)
    math_dir.mkdir(parents=True, exist_ok=True)
    # Обрабатываем по одному каналу, чтобы не хранить второй float32-куб.
    mean_image = np.zeros((y, x), dtype=np.float32)
    for index in range(k):
        channel = robust_normalize_image(cube[:, :, index], lower, upper)
        save_grayscale_image(channel, visual / "channels" / f"channel_{index + 1:02d}.png")
        mean_image += channel
    mean_image /= k
    save_grayscale_image(mean_image, visual / "mean_spectrum.png")

    if preview is not None:
        number, black, white = preview
        if not (1 <= number <= k and black < white):
            raise ValueError("Проверьте номер канала и окно яркости")
        raw_channel = cube[:, :, number - 1].astype(np.float32)
        save_grayscale_image((raw_channel - black) / (white - black), visual / "preview.png")

    rgb = build_rgb_image(cube, wavelength_min_nm=490, wavelength_max_nm=1000)
    normalized_rgb = np.stack(
        [robust_normalize_image(rgb[:, :, i], lower, upper) for i in range(3)], axis=-1
    )
    save_rgb_image(normalized_rgb, visual / "rgb.png")
    del normalized_rgb, rgb

    block = min(100_000, max(1, 1_000_000 // k))
    spectrum = calculate_mean_spectrum(cube)
    parameters = {"method": method, "percentile": anomaly}
    if spatial_metadata is not None:
        parameters["spatial"] = spatial_metadata
        (output / "spatial.json").write_text(json.dumps(spatial_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(math_dir / "mean_spectrum.npy", spectrum)
    algorithm_started = perf_counter()
    if method in CONTRASTS or method in CONTROLS:
        distance, details = contrast_map(cube, method, inner=inner, outer=outer, bands=bands,
                                         backend=backend, workers=workers)
        parameters.update(details)
        label = (f"{CONTRASTS[method]} · каналов {len(details['channels'])}" if method in CONTRASTS
                 else f"{CONTROLS[method]} · контроль")
    elif method == "sam":
        distance = spectral_angle_map(cube, reference, pixel=pixel, inner=inner, outer=outer,
                                      workers=workers)
        parameters.update(workers=cpu_worker_count(workers))
        parameters.update(reference=reference, unit="rad")
        if reference == "pixel":
            parameters["pixel"] = list(pixel)
            np.save(math_dir / "reference_spectrum.npy", cube[pixel[1], pixel[0]])
        target_label = (f"X {pixel[0]} · Y {pixel[1]}" if reference == "pixel"
                        else "локальный фон" if reference == "local" else "средний спектр")
        label = f"SAM · {target_label} · рад"
    else:
        covariance = calculate_covariance_matrix(cube, spectrum, block_size=block)
        np.save(math_dir / "covariance_matrix.npy", covariance)
        if method == "local_rx":
            distance, details = local_rx_map(cube, spectrum, covariance,
                                            inner=inner, outer=outer, components=components, workers=workers)
            parameters.update(details)
            feature_label = f"PCA {details['components']}" if details["pca"] else f"{k} каналов"
            label = f"Локальный RX · D² · {feature_label}"
        else:
            distance = calculate_mahalanobis_distance_map(cube, spectrum, covariance, block_size=block)
            label = "Квадрат расстояния Махаланобиса"
    parameters["algorithm_seconds"] = round(perf_counter() - algorithm_started, 6)
    if uses_window(method, reference):
        parameters.update(inner=inner, outer=outer)
        if spatial_metadata is not None:
            gsd = spatial_metadata['target_gsd_m']
            parameters['window_sides_m'] = {'inner': inner * gsd, 'outer': outer * gsd}
    valid = np.isfinite(distance)
    if not valid.any():
        raise ValueError("Нет ненулевых спектров для расчёта SAM")
    mask = create_anomaly_mask(distance, percentile=anomaly)
    parameters["threshold"] = float(np.percentile(distance[valid], anomaly))
    parameters["invalid_pixels"] = int((~valid).sum())
    for name, array in (("distance_map", distance), ("anomaly_mask", mask)):
        np.save(math_dir / f"{name}.npy", array)
    score_name = "mahalanobis_distance.png" if method == "global_rx" else "score.png"
    mask_name = "mahalanobis_anomalies_red.png" if method == "global_rx" else "anomalies.png"
    save_distance_map(stretch_distance_map(distance), math_dir / score_name)
    save_anomaly_overlay(highlight_anomalies(mean_image, mask),
                         math_dir / mask_name)
    save_mask_layer(mask, math_dir / "mask.png")
    (math_dir / "parameters.json").write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"x": x, "y": y, "k": k, "spectrum": spectrum.tolist(), "count": int(mask.sum()),
            "method": method, "parameters": parameters, "label": label,
            "spatial": spatial_metadata,
            "layers": {"distance": f"{math_dir.name}/{score_name}",
                       "mask": f"{math_dir.name}/{mask_name}",
                       "mask_layer": f"{math_dir.name}/mask.png"}}


def main() -> None:
    result = analyze_rww(INPUT_FILE, OUTPUT_DIR)
    print(f"Куб [Y, X, K]: {result['y']} × {result['x']} × {result['k']}")
    print(f"Выделено пикселей: {result['count']}. Результат: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
