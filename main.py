"""Общий конвейер анализа RWW и точка входа для пакетного запуска."""

from pathlib import Path

import numpy as np

from cube_builder import frames_to_cube
from frame_splitter import split_frames
from mahalanobis.anomaly_mask import create_anomaly_mask
from mahalanobis.covariance import calculate_covariance_matrix
from mahalanobis.distance import calculate_mahalanobis_distance_map
from mahalanobis.distance_visualization import stretch_distance_map
from mahalanobis.image_saver import save_anomaly_overlay, save_distance_map
from mahalanobis.mean_spectrum import calculate_mean_spectrum
from mahalanobis.overlay import highlight_anomalies
from rww_reader import RWWConfig, read_rww
from visualization.image_saver import save_grayscale_image
from visualization.rgb_builder import build_rgb_image
from visualization.rgb_image_saver import save_rgb_image
from visualization.robust_normalizer import robust_normalize_image

INPUT_FILE = Path("data/input/file.rww")
OUTPUT_DIR = Path("data/output")
LOWER_PERCENTILE = 1.0
UPPER_PERCENTILE = 98.0
ANOMALY_PERCENTILE = 98.0


def analyze_rww(path: Path, output: Path, config: RWWConfig | None = None, *,
                lower: float = LOWER_PERCENTILE, upper: float = UPPER_PERCENTILE,
                anomaly: float = ANOMALY_PERCENTILE,
                preview: tuple[int, int, int] | None = None) -> dict:
    """Рассчитать изображения и массивы в указанном каталоге."""
    if not 0 <= lower < upper <= 100 or not 0 < anomaly < 100:
        raise ValueError("Проверьте границы процентилей")
    rww = read_rww(path, config)
    config = rww.config
    frames = split_frames(rww.payload, config.x_size, config.k_size)
    del rww
    cube = frames_to_cube(frames, config.x_size, config.k_size)
    del frames
    y, x, k = cube.shape

    visual = output / "visualization"
    math_dir = output / "mahalanobis"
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
    covariance = calculate_covariance_matrix(cube, spectrum, block_size=block)
    distance = calculate_mahalanobis_distance_map(cube, spectrum, covariance, block_size=block)
    mask = create_anomaly_mask(distance, percentile=anomaly)
    for name, array in (("mean_spectrum", spectrum), ("covariance_matrix", covariance),
                        ("distance_map", distance), ("anomaly_mask", mask)):
        np.save(math_dir / f"{name}.npy", array)
    save_distance_map(stretch_distance_map(distance), math_dir / "mahalanobis_distance.png")
    save_anomaly_overlay(highlight_anomalies(mean_image, mask),
                         math_dir / "mahalanobis_anomalies_red.png")
    return {"x": x, "y": y, "k": k, "spectrum": spectrum.tolist(), "count": int(mask.sum())}


def main() -> None:
    result = analyze_rww(INPUT_FILE, OUTPUT_DIR)
    print(f"Куб [Y, X, K]: {result['y']} × {result['x']} × {result['k']}")
    print(f"Выделено пикселей: {result['count']}. Результат: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
