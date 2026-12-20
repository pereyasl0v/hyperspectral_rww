"""Усреднение площадей пространственных пикселей куба [Y, X, K]."""

import math

import numpy as np


def spatial_plan(shape, height, speed, line_rate, target_gsd):
    """Сетка с началом в углу исходного кадра, только полные целевые пиксели."""
    y, x, k = map(int, shape)
    if min(y, x, k) <= 0:
        raise ValueError("Куб должен иметь положительные размеры")
    values = (height, speed, line_rate, target_gsd)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("H, V, ν и GSD спутника должны быть положительными конечными числами")
    gx, gy = 0.38 * (height / 1000), speed / line_rate
    if not all(math.isfinite(v) and v > 0 for v in (gx, gy, gx * gy, target_gsd ** 2 if target_gsd < 1e154 else math.inf)):
        raise ValueError("Масштаб вне численного диапазона")

    def axis(size, gsd):
        factor = target_gsd / gsd
        if not math.isfinite(factor):
            raise ValueError("Коэффициент укрупнения вне численного диапазона")
        if factor < 1 and not math.isclose(factor, 1, rel_tol=1e-14):
            raise ValueError("Целевой пиксель меньше исходного по одной из осей: требуется повышение пространственной детализации")
        rounded = round(factor)
        if math.isclose(factor, rounded, rel_tol=1e-14):
            factor = float(rounded)
        quotient = size / factor
        nearest = round(quotient)
        count = nearest if math.isclose(quotient, nearest, rel_tol=1e-14) else math.floor(quotient)
        if count < 1:
            raise ValueError("Целевой пиксель не помещается в исходный снимок")
        crop = max(0.0, size - count * factor)
        return factor, count, crop

    bx, nx, cx = axis(x, gx)
    by, ny, cy = axis(y, gy)
    if not all(math.isfinite(v) for v in (x * gx, y * gy, nx * target_gsd, ny * target_gsd)):
        raise ValueError("Размер области вне численного диапазона")
    return {
        "model": "nadir_flat_area_mean", "edge_policy": "crop_right_bottom",
        "assumption": "0.38 m at 1000 m is cross-track GSD; verify with instrument passport",
        "focal_length_mm": 16.58,
        "height_m": height, "speed_m_s": speed, "line_rate_hz": line_rate,
        "target_gsd_m": target_gsd,
        "source_gsd_m": {"x": gx, "y": gy},
        "result_gsd_m": {"x": target_gsd, "y": target_gsd},
        "factors": {"x": bx, "y": by},
        "source_shape_yxk": [y, x, k], "result_shape_yxk": [ny, nx, k],
        "cropped_source_pixels": {"x": cx, "y": cy},
        "cropped_m": {"x": cx * gx, "y": cy * gy},
        "retained_fraction": (1 - cx / x) * (1 - cy / y),
        "pixel_area_m2": target_gsd * target_gsd,
        "dtype": "float32",
    }


def _average_axis(values, axis, factor, count):
    if factor == 1:
        return values
    moved = np.moveaxis(values, axis, 0)
    result = np.empty((count, *moved.shape[1:]), dtype=np.float64)
    for i in range(count):
        start, end = i * factor, min((i + 1) * factor, len(moved))
        lo, hi = math.floor(start), math.ceil(end)
        indices = np.arange(lo, hi)
        weights = np.minimum(end, indices + 1) - np.maximum(start, indices)
        weights /= weights.sum()
        result[i] = np.einsum("i,i...->...", weights, moved[lo:hi], dtype=np.float64)
    return np.moveaxis(result, 0, axis)


def resample_cube(cube, height, speed, line_rate, target_gsd):
    """Прямоугольное интегрирование RAW; float64 накопление, float32 результат."""
    cube = np.asarray(cube)
    if cube.ndim != 3:
        raise ValueError("Ожидается куб [Y, X, K]")
    plan = spatial_plan(cube.shape, height, speed, line_rate, target_gsd)
    ny, nx, k = plan["result_shape_yxk"]
    bx, by = plan["factors"]["x"], plan["factors"]["y"]
    if bx.is_integer() and by.is_integer():
        ix, iy = int(bx), int(by)
        result = cube[:ny * iy, :nx * ix].reshape(ny, iy, nx, ix, k).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)
    else:
        result = np.empty((ny, nx, k), dtype=np.float32)
        axes = sorted(((0, by, ny), (1, bx, nx)), key=lambda a: -a[1])
        # Ограничиваем промежуточную память спектральными блоками.
        for start in range(0, k, 8):
            values = cube[..., start:start + 8]
            for axis, factor, count in axes:
                values = _average_axis(values, axis, factor, count)
            result[..., start:start + 8] = values
    return result, plan
