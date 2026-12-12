"""Локальные спектральные контрасты LSC/RLSC и контрольные очереди пикселей."""

from math import isqrt

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from compute_backend import cpu_worker_count, parallel_map, resolve_backend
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


def _ring_mean_gpu(image, inner, outer, cp):
    """GPU-эквивалент интегрального среднего с тем же symmetric-padding."""
    values = cp.asarray(image, dtype=cp.float64)
    pad = outer // 2
    border = cp.pad(values - values[0, 0], pad, mode="symmetric")
    integral = cp.pad(border, ((1, 0), (1, 0)))
    cp.cumsum(integral, axis=0, out=integral)
    cp.cumsum(integral, axis=1, out=integral)
    h, w = values.shape

    def square(width):
        a = pad - width // 2
        b = a + width
        return (integral[b:b+h, b:b+w] - integral[a:a+h, b:b+w]
                - integral[b:b+h, a:a+w] + integral[a:a+h, a:a+w])

    background = values[0, 0] + (square(outer) - square(inner)) / (outer**2 - inner**2)
    return cp.asnumpy(background)


def _mad_band(image, inner, outer, result, workers=1):
    """CPU RLSC: независимые плитки считают медиану и MAD параллельно."""
    floor = 1e-10
    if image.shape[1] > 1:
        floor = max(floor, float(np.median(np.abs(np.diff(image, axis=1)))) / 0.95387255)
    radius = outer // 2
    ring = np.ones((outer, outer), dtype=bool)
    start = (outer - inner) // 2
    ring[start:start+inner, start:start+inner] = False
    padded = np.pad(image, radius, mode="symmetric")
    windows = sliding_window_view(padded, (outer, outer))
    # Около миллиона значений на плитку: ограничивает временную память каждого потока.
    side = max(1, isqrt(1_000_000 // int(ring.sum())))

    def calculate(bounds):
        y0, y1, x0, x1 = bounds
        tile = np.s_[y0:y1, x0:x1]
        samples = np.ascontiguousarray(windows[tile][..., ring])
        center = np.median(samples, axis=-1)
        samples -= center[..., None]
        np.abs(samples, out=samples)
        mad = np.median(samples, axis=-1, overwrite_input=True)
        scale = np.maximum(MAD_SCALE * mad, floor)
        contribution = np.minimum(LIMIT, np.abs(image[tile] - center) / scale)
        return bounds, contribution

    for bounds, contribution in parallel_map(calculate, _tiles(image.shape, side), workers):
        y0, y1, x0, x1 = bounds
        result[y0:y1, x0:x1] += contribution
    return floor


def _mad_band_gpu(image, inner, outer, cp):
    """GPU RLSC по плиткам; размер плитки адаптируется к свободной VRAM."""
    values = cp.asarray(image, dtype=cp.float64)
    floor = 1e-10
    if image.shape[1] > 1:
        differences = cp.diff(values, axis=1)
        cp.abs(differences, out=differences)
        floor = max(floor, float(cp.median(differences).item()) / 0.95387255)
        del differences

    radius = outer // 2
    ring = np.ones((outer, outer), dtype=bool)
    start = (outer - inner) // 2
    ring[start:start+inner, start:start+inner] = False
    ring_gpu = cp.asarray(ring)
    padded = cp.pad(values, radius, mode="symmetric")
    windows = cp.lib.stride_tricks.sliding_window_view(padded, (outer, outer))

    free, _ = cp.cuda.runtime.memGetInfo()
    # Консервативная оценка: на временные массивы median резервируется до 4x.
    budget = min(64 * 1024**2, max(4 * 1024**2, int(free * 0.10)))
    max_elements = max(4096, min(1_000_000, budget // (8 * 4)))
    side = max(1, min(256, isqrt(max_elements // int(ring.sum()))))
    output = np.empty(image.shape, dtype=np.float64)

    for y0, y1, x0, x1 in _tiles(image.shape, side):
        tile = np.s_[y0:y1, x0:x1]
        samples = cp.ascontiguousarray(windows[tile][..., ring_gpu])
        center = cp.median(samples, axis=-1)
        samples -= center[..., None]
        cp.abs(samples, out=samples)
        mad = cp.median(samples, axis=-1)
        scale = cp.maximum(MAD_SCALE * mad, floor)
        contribution = cp.minimum(LIMIT, cp.abs(values[tile] - center) / scale)
        output[tile] = cp.asnumpy(contribution)
        del samples, center, mad, scale, contribution

    cp.cuda.get_current_stream().synchronize()
    return floor, output


def _priority(order):
    # Чем раньше пиксель расположен в очереди, тем выше значение на карте.
    values = np.empty(order.size, dtype=np.float64)
    values[order] = np.arange(order.size, 0, -1)
    return values


def _calculate_contrast(cube, method, indices, inner, outer, backend, cp, workers):
    shape = cube.shape[:2]
    result = np.zeros(shape, dtype=np.float64)
    if method == "brightness":
        if backend == "gpu":
            total = cp.zeros(shape, dtype=cp.float64)
            for i in indices:
                total += cp.asarray(cube[..., i], dtype=cp.float64)
            total /= len(indices)
            background = _ring_mean_gpu(total, inner, outer, cp)
            return np.abs(cp.asnumpy(total) - background), []
        for i in indices:
            result += cube[..., i]
        result /= len(indices)
        return np.abs(result - _ring_mean(result, inner, outer)), []

    norm = None
    if method in ("shape", "madshape"):
        norm = np.zeros(shape, dtype=np.float64)
        for i in indices:
            norm += np.abs(cube[..., i].astype(np.float64))
        np.maximum(norm, 1e-12, out=norm)

    floors = []
    if method in ("mad", "madshape"):
        for i in indices:
            image = cube[..., i].astype(np.float64)
            if norm is not None:
                image /= norm
            if backend == "gpu":
                floor, contribution = _mad_band_gpu(image, inner, outer, cp)
                floors.append(floor)
                result += contribution
            else:
                floors.append(_mad_band(image, inner, outer, result, workers))
        return result / len(indices), floors

    def calculate_band(i):
        image = cube[..., i].astype(np.float64)
        if norm is not None:
            image /= norm
        if backend == "gpu":
            background = _ring_mean_gpu(image, inner, outer, cp)
        else:
            background = _ring_mean(image, inner, outer)
        return np.abs(image - background)

    band_workers = 1 if backend == "gpu" else min(2, workers)
    for contribution in parallel_map(calculate_band, indices, band_workers):
        result += contribution
    return result / len(indices), floors


def contrast_map(cube, method, *, inner=3, outer=11, bands=12, backend="auto", workers=None):
    """Вернуть карту [Y, X] и параметры, необходимые для повторения расчёта."""
    validate_method(method, "local", inner, outer, bands)
    if backend not in ("auto", "cpu", "gpu"):
        raise ValueError("Вычислитель должен быть auto, cpu или gpu")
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
        raw, a = contrast_map(cube, "mad", inner=inner, outer=outer, bands=bands,
                              backend=backend, workers=workers)
        norm, b = contrast_map(cube, "madshape", inner=inner, outer=outer, bands=bands,
                               backend=backend, workers=workers)
        merged = np.column_stack([np.argsort(-v.ravel(), kind="stable") for v in (raw, norm)]).ravel()
        _, first = np.unique(merged, return_index=True)
        details.update(unit="priority", queues=[a, b],
                       compute_backend=a.get("compute_backend", "cpu"),
                       workers=a.get("workers", 1))
        return _priority(merged[np.sort(first)]).reshape(shape), details

    selected_backend, cp = resolve_backend(backend, pixels=shape[0] * shape[1])
    worker_count = cpu_worker_count(workers)
    if selected_backend == "gpu":
        worker_count = 1
    try:
        result, floors = _calculate_contrast(
            cube, method, indices, inner, outer, selected_backend, cp, worker_count
        )
    except Exception as error:
        if backend != "auto" or selected_backend != "gpu":
            raise
        try:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
        selected_backend, cp = "cpu", None
        worker_count = cpu_worker_count(workers)
        result, floors = _calculate_contrast(
            cube, method, indices, inner, outer, selected_backend, cp, worker_count
        )
        details["gpu_fallback_reason"] = f"{type(error).__name__}: {error}"[:240]

    details.update(compute_backend=selected_backend, workers=worker_count)
    if floors:
        details.update(scale_floor=floors, mad_scale=MAD_SCALE, clip=LIMIT)
    return result, details
