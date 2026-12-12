"""Локальные спектральные контрасты LSC/RLSC и контрольные очереди пикселей."""

from math import isqrt

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from spectral_methods import _tiles, validate_windows

CONTRASTS = {
    "brightness": "Контраст яркости",
    "l1": "Локальный спектральный контраст LSC",
    "shape": "Разность формы спектра",
    "mad": "Робастный локальный спектральный контраст RLSC (MAD)",
    "madshape": "MAD формы спектра",
    "alternate": "Две очереди MAD",
}
CONTROLS = {"raster": "Построчная очередь", "random": "Случайная очередь"}
METHODS = ("global_rx", "local_rx", "sam", *CONTRASTS, *CONTROLS)
SEED = 20261212
MAD_SCALE = 1.4826
LIMIT = 8.0


def uses_window(method, reference):
    return method in CONTRASTS or method == "local_rx" or (method == "sam" and reference == "local")


def validate_method(method, reference, inner, outer, bands):
    if method not in METHODS:
        raise ValueError("Неизвестный метод анализа")
    if uses_window(method, reference):
        validate_windows(inner, outer)
    if method in CONTRASTS and bands not in (0, 12):
        raise ValueError("Для контраста выберите 12 каналов или все каналы")


def _ring_mean(image, inner, outer):
    """Среднее в кольце по интегральному изображению с зеркальными краями."""
    pad = outer // 2
    border = np.pad(image - image[0, 0], pad, mode="symmetric")
    integral = np.pad(border, ((1, 0), (1, 0)))
    integral.cumsum(axis=0, out=integral)
    integral.cumsum(axis=1, out=integral)
    h, w = image.shape

    def square(width):
        a = pad - width // 2
        b = a + width
        return (integral[b:b+h, b:b+w] - integral[a:a+h, b:b+w]
                - integral[b:b+h, a:a+w] + integral[a:a+h, a:a+w])

    return image[0, 0] + (square(outer) - square(inner)) / (outer**2 - inner**2)


def _mad_band(image, inner, outer, result):
    # Оценка по горизонтальным разностям сцены, не калибровка шума датчика.
    floor = 1e-10
    if image.shape[1] > 1:
        floor = max(floor, float(np.median(np.abs(np.diff(image, axis=1)))) / 0.95387255)
    radius = outer // 2
    ring = np.ones((outer, outer), dtype=bool)
    start = (outer - inner) // 2
    ring[start:start+inner, start:start+inner] = False
    padded = np.pad(image, radius, mode="symmetric")
    windows = sliding_window_view(padded, (outer, outer))
    # Не материализуем сразу все окрестности многоканального снимка.
    side = max(1, isqrt(1_000_000 // int(ring.sum())))
    for y0, y1, x0, x1 in _tiles(image.shape, side):
        tile = np.s_[y0:y1, x0:x1]
        samples = np.ascontiguousarray(windows[tile][..., ring])
        center = np.median(samples, axis=-1)
        samples -= center[..., None]
        np.abs(samples, out=samples)
        mad = np.median(samples, axis=-1, overwrite_input=True)
        scale = np.maximum(MAD_SCALE * mad, floor)
        result[tile] += np.minimum(LIMIT, np.abs(image[tile] - center) / scale)
    return floor


def _priority(order):
    # Чем раньше пиксель расположен в очереди, тем выше значение на карте.
    values = np.empty(order.size, dtype=np.float64)
    values[order] = np.arange(order.size, 0, -1)
    return values


def contrast_map(cube, method, *, inner=3, outer=11, bands=12):
    """Вернуть карту [Y, X] и параметры, необходимые для повторения расчёта."""
    validate_method(method, "local", inner, outer, bands)
    shape = cube.shape[:2]
    if method in CONTROLS:
        order = np.arange(shape[0] * shape[1])
        details = {"unit": "priority"}
        if method == "random":
            np.random.default_rng(SEED).shuffle(order)
            details["seed"] = SEED
        return _priority(order).reshape(shape), details
    if method not in CONTRASTS:
        raise ValueError("Ожидается метод локального контраста")
    k = cube.shape[-1]
    indices = np.rint(np.linspace(0, k - 1, min(k, bands or k))).astype(int)
    details = {"bands": bands, "channels": (indices + 1).tolist(), "boundary": "symmetric"}
    if method == "alternate":
        raw, a = contrast_map(cube, "mad", inner=inner, outer=outer, bands=bands)
        norm, b = contrast_map(cube, "madshape", inner=inner, outer=outer, bands=bands)
        # Берём по одному из двух списков, сохраняя первое вхождение пикселя.
        merged = np.column_stack([np.argsort(-v.ravel(), kind="stable") for v in (raw, norm)]).ravel()
        _, first = np.unique(merged, return_index=True)
        details.update(unit="priority", queues=[a, b])
        return _priority(merged[np.sort(first)]).reshape(shape), details

    result = np.zeros(shape, dtype=np.float64)
    if method == "brightness":
        for i in indices:
            result += cube[..., i]
        result /= len(indices)
        return np.abs(result - _ring_mean(result, inner, outer)), details

    norm = None
    if method in ("shape", "madshape"):
        norm = np.zeros(shape, dtype=np.float64)
        for i in indices:
            norm += np.abs(cube[..., i].astype(np.float64))
        np.maximum(norm, 1e-12, out=norm)
    floors = []
    for i in indices:
        image = cube[..., i].astype(np.float64)
        if norm is not None:
            image /= norm
        if method in ("mad", "madshape"):
            floors.append(_mad_band(image, inner, outer, result))
        else:
            result += np.abs(image - _ring_mean(image, inner, outer))
    if floors:
        details.update(scale_floor=floors, mad_scale=MAD_SCALE, clip=LIMIT)
    return result / len(indices), details
