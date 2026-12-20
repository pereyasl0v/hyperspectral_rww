"""Векторизованные спектральные методы и локальные статистики."""

import numpy as np

from compute_backend import cpu_worker_count, parallel_map


def validate_windows(inner, outer):
    if (not isinstance(inner, int) or not isinstance(outer, int)
            or not (1 <= inner < outer <= 101 and inner % 2 and outer % 2)):
        raise ValueError("Размеры окон должны быть нечётными: 1 ≤ исключение < фон ≤ 101 пикс.")


def _tiles(shape, side):
    for y in range(0, shape[0], side):
        for x in range(0, shape[1], side):
            yield y, min(y + side, shape[0]), x, min(x + side, shape[1])


def _neighborhood(features, bounds, inner, outer):
    """Обрезанные границами снимка окна. Отражённые пиксели не добавляются."""
    y0, y1, x0, x1 = bounds
    radius = outer // 2
    top, bottom = max(0, y0 - radius), min(features.shape[0], y1 + radius)
    left, right = max(0, x0 - radius), min(features.shape[1], x1 + radius)
    tile = features[top:bottom, left:right].astype(np.float64)
    yy, xx = np.arange(y0, y1), np.arange(x0, x1)
    windows = []
    counts = []
    for width in (outer, inner):
        r = width // 2
        ya, yb = np.maximum(yy - r, 0) - top, np.minimum(yy + r + 1, features.shape[0]) - top
        xa, xb = np.maximum(xx - r, 0) - left, np.minimum(xx + r + 1, features.shape[1]) - left
        windows.append((ya[:, None], yb[:, None], xa[None, :], xb[None, :]))
        counts.append((yb - ya)[:, None] * (xb - xa)[None, :])
    count = counts[0] - counts[1]
    if np.any(count < 2):
        raise ValueError("В фоновой области меньше двух пикселей. Уменьшите зону исключения или увеличьте окно фона.")

    def ring_sum(values):
        integral = np.pad(values.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0), (0, 0)))
        sums = []
        for ya, yb, xa, xb in windows:
            sums.append(integral[yb, xb] - integral[ya, xb] - integral[yb, xa] + integral[ya, xa])
        return sums[0] - sums[1]

    return tile, count, ring_sum


def spectral_angle_map(cube, reference="local", *, pixel=None, inner=5, outer=21, workers=None):
    """SAM в радианах. Нулевые спектры дают NaN и исключаются из маски."""
    if reference not in ("local", "mean", "pixel"):
        raise ValueError("Эталон SAM должен быть локальным фоном, средним спектром или выбранным пикселем")
    target = None
    if reference == "local":
        validate_windows(inner, outer)
    elif reference == "pixel":
        if (pixel is None or len(pixel) != 2 or not all(isinstance(v, int) for v in pixel)
                or not (0 <= pixel[0] < cube.shape[1] and 0 <= pixel[1] < cube.shape[0])):
            raise ValueError("Выберите эталонный пиксель на изображении")
        target = cube[pixel[1], pixel[0]].astype(np.float64)
    else:
        target = cube.mean(axis=(0, 1), dtype=np.float64)
    if reference != "local" and not np.any(target):
        raise ValueError("Эталонный спектр нулевой. Выберите другой пиксель или фон.")
    result = np.full(cube.shape[:2], np.nan)
    worker_count = cpu_worker_count(workers)

    def calculate(bounds):
        y0, y1, x0, x1 = bounds
        samples = cube[y0:y1, x0:x1].astype(np.float64)
        local_target = target
        if reference == "local":
            tile, count, ring_sum = _neighborhood(cube, bounds, inner, outer)
            local_target = ring_sum(tile) / count[..., None]
        denominator = np.linalg.norm(samples, axis=-1) * np.linalg.norm(local_target, axis=-1)
        cosine = np.divide(np.sum(samples * local_target, axis=-1), denominator,
                           out=np.full(denominator.shape, np.nan), where=denominator > 0)
        return bounds, np.arccos(np.clip(cosine, -1, 1))

    for bounds, values in parallel_map(calculate, _tiles(cube.shape, 128), worker_count):
        y0, y1, x0, x1 = bounds
        result[y0:y1, x0:x1] = values
    return result


def local_rx_map(cube, mean, covariance, *, inner=5, outer=21, components=8, shrinkage=0.01,
                 workers=None):
    """Локальные среднее и полная ковариация в кольце, затем D².

    components=0 сохраняет все каналы. При PCA сохраняются направления с
    наибольшей дисперсией. Усадка ковариации к scale*I обеспечивает обратимость.
    Вторые моменты и решение систем вычисляются плитками с ограничением памяти.
    """
    validate_windows(inner, outer)
    if components not in (0, 8, 16):
        raise ValueError("Для RX выберите все каналы или PCA с 8 / 16 компонентами")
    if not 0 < shrinkage <= 1:
        raise ValueError("Коэффициент регуляризации должен быть от 0 до 1")
    k = cube.shape[2]
    q = min(components or k, k)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if q < k:
        basis = eigenvectors[:, -q:]
        features = np.empty((*cube.shape[:2], q), dtype=np.float64)
        flat = features.reshape(-1, q)
        samples = cube.reshape(-1, k)
        for start in range(0, len(samples), 8192):
            flat[start:start + 8192] = (samples[start:start + 8192].astype(np.float64) - mean) @ basis
    else:
        basis = None
        features = cube
    floor = max(float(np.maximum(eigenvalues[-q:], 0).mean()) * 1e-8, 1e-12)
    result = np.empty(cube.shape[:2], dtype=np.float64)
    side = max(1, min(128, int(np.sqrt(1_000_000 / (q * q)))))
    ii, jj = np.triu_indices(q)
    diagonal = np.arange(q)
    # RX формирует q×q матрицу на каждый пиксель; ограничиваем число потоков памятью.
    worker_count = min(2, cpu_worker_count(workers))

    def calculate(bounds):
        y0, y1, x0, x1 = bounds
        tile, count, ring_sum = _neighborhood(features, bounds, inner, outer)
        offset = np.zeros(q) if basis is not None else mean
        tile -= offset
        local_mean = ring_sum(tile) / count[..., None]
        local_cov = np.empty((*count.shape, q, q), dtype=np.float64)
        for start in range(0, len(ii), 16):
            a, b = ii[start:start + 16], jj[start:start + 16]
            moment = ring_sum(tile[..., a] * tile[..., b])
            cov = (moment - count[..., None] * local_mean[..., a] * local_mean[..., b]) / (count[..., None] - 1)
            local_cov[..., a, b] = cov
            local_cov[..., b, a] = cov
        scale = np.maximum(np.trace(local_cov, axis1=-2, axis2=-1) / q, floor)
        local_cov *= 1 - shrinkage
        local_cov[..., diagonal, diagonal] += (shrinkage * scale + floor)[..., None]
        delta = features[y0:y1, x0:x1].astype(np.float64) - offset - local_mean
        solved = np.linalg.solve(local_cov, delta[..., None])[..., 0]
        return bounds, np.maximum(np.sum(delta * solved, axis=-1), 0)

    for bounds, values in parallel_map(calculate, _tiles(cube.shape, side), worker_count):
        y0, y1, x0, x1 = bounds
        result[y0:y1, x0:x1] = values
    return result, {"components": q, "pca": basis is not None,
                    "shrinkage": shrinkage, "workers": worker_count}
