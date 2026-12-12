"""Замыкание бинарной маски и фильтрация связных областей.

Порядок: замыкание → исключение недопустимых пикселей → геометрия.
Исходная спектральная карта и исходная пороговая маска не меняются.
"""

from array import array
from dataclasses import asdict, dataclass
import csv
import math

import numpy as np


@dataclass(frozen=True)
class MaskFilterConfig:
    closing_radius: int = 0
    geometry: bool = False
    min_area: int = 1
    max_area: int = 0
    max_length: int = 0
    max_elongation: float = 0
    min_extent: float = 0
    connectivity: int = 8

    def __post_init__(self):
        for value in (self.closing_radius, self.min_area, self.max_area, self.max_length, self.connectivity):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError("Размеры и площади должны быть целыми числами")
        if not 0 <= self.closing_radius <= 12:
            raise ValueError("Радиус замыкания должен быть от 0 до 12 пикселей")
        if not (1 <= self.min_area <= 4_000_000 and 0 <= self.max_area <= 4_000_000):
            raise ValueError("Площадь должна быть в диапазоне 1–4000000 пикселей, максимум 0 отключает ограничение")
        if self.max_area and self.max_area < self.min_area:
            raise ValueError("Максимальная площадь должна быть не меньше минимальной")
        if not 0 <= self.max_length <= 65535:
            raise ValueError("Максимальная длина должна быть от 0 до 65535 пикселей")
        if not math.isfinite(self.max_elongation) or not (self.max_elongation == 0 or self.max_elongation >= 1):
            raise ValueError("Вытянутость должна быть не меньше 1, значение 0 отключает ограничение")
        if not math.isfinite(self.min_extent) or not 0 <= self.min_extent <= 1:
            raise ValueError("Заполненность должна быть от 0 до 100%")
        if self.connectivity not in (4, 8):
            raise ValueError("Связность должна быть 4 или 8")
        if not isinstance(self.geometry, bool):
            raise ValueError("Проверьте переключатель геометрической фильтрации")

    def to_dict(self):
        return asdict(self)


def binary_closing(mask, radius):
    """Квадрат (2r+1) × (2r+1), продолжение нулями за краями снимка.

    Дополнительное поле сохраняет области у края при расширении и последующем
    сжатии. Суммы в квадрате вычисляются за O(YX), независимо от радиуса.
    """
    if radius == 0:
        return mask.copy()

    def counts(values):
        padded = np.pad(values, radius)
        integral = np.pad(padded.astype(np.int32), ((1, 0), (1, 0)))
        integral = integral.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
        side = 2 * radius + 1
        return integral[side:, side:] - integral[:-side, side:] - integral[side:, :-side] + integral[:-side, :-side]

    padded = np.pad(mask, 2 * radius)
    expanded = counts(padded) > 0
    closed = counts(expanded) == (2 * radius + 1) ** 2
    return closed[2 * radius:-2 * radius, 2 * radius:-2 * radius]


def _runs(mask, connectivity):
    """Маркировка по горизонтальным сериям, без Python-объекта на каждый пиксель."""
    parent, ys, starts, ends = (array("i") for _ in range(4))

    def find(i):
        root = i
        while parent[root] >= 0:
            root = parent[root]
        while i != root:
            next_i = parent[i]
            parent[i] = root
            i = next_i
        return root

    def union(a, b):
        a, b = find(a), find(b)
        if a == b:
            return
        if parent[a] > parent[b]:
            a, b = b, a
        parent[a] += parent[b]
        parent[b] = a

    previous = []
    margin = int(connectivity == 8)
    for y, row in enumerate(mask):
        changes = np.diff(np.pad(row.astype(np.int8), (1, 1)))
        current = []
        pos = 0
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            start, end = int(start), int(end)
            index = len(parent)
            parent.append(-1)
            ys.append(y)
            starts.append(start)
            ends.append(end)
            current.append((start, end, index))
            while pos < len(previous) and previous[pos][1] + margin <= start:
                pos += 1
            j = pos
            while j < len(previous) and previous[j][0] - margin < end:
                union(index, previous[j][2])
                j += 1
        previous = current
    roots = np.fromiter((find(i) for i in range(len(parent))), dtype=np.int32, count=len(parent))
    _, labels = np.unique(roots, return_inverse=True)
    return np.asarray(ys), np.asarray(starts), np.asarray(ends), labels


def label_mask_components(mask, connectivity=8):
    """Вернуть карту меток связных областей; фон имеет метку 0, компоненты — 1..N."""
    source = np.asarray(mask, dtype=bool)
    if source.ndim != 2 or not source.size or source.size > 4_000_000:
        raise ValueError("Нужна двумерная маска размером до 4 млн пикселей")
    if connectivity not in (4, 8):
        raise ValueError("Связность должна быть 4 или 8")
    yy, starts, ends, labels = _runs(source, connectivity)
    result = np.zeros(source.shape, dtype=np.int32)
    for y, start, end, label in zip(yy, starts, ends, labels):
        result[y, start:end] = int(label) + 1
    return result


def filter_mask(mask, config=None, *, valid=None):
    config = config or MaskFilterConfig()
    source = np.asarray(mask, dtype=bool)
    if source.ndim != 2 or not source.size or source.size > 4_000_000:
        raise ValueError("Нужна двумерная маска размером до 4 млн пикселей")
    if valid is not None and np.shape(valid) != source.shape:
        raise ValueError("Размер карты допустимых пикселей не совпадает с маской")
    allowed = np.ones_like(source) if valid is None else np.asarray(valid, dtype=bool)
    raw = source & allowed
    closed = binary_closing(raw, config.closing_radius) & allowed
    yy, start, end, labels = _runs(closed, config.connectivity)
    n = int(labels.max()) + 1 if labels.size else 0
    area = np.bincount(labels, weights=end - start, minlength=n).astype(np.int64)
    min_x, min_y = np.full(n, source.shape[1]), np.full(n, source.shape[0])
    max_x, max_y = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    np.minimum.at(min_x, labels, start)
    np.minimum.at(min_y, labels, yy)
    np.maximum.at(max_x, labels, end)
    np.maximum.at(max_y, labels, yy + 1)
    width, height = max_x - min_x, max_y - min_y
    # Моменты относительно угла области устойчивы и на длинных снимках.
    s, e = (start - min_x[labels]).astype(float), (end - min_x[labels]).astype(float)
    y = (yy - min_y[labels]).astype(float)
    length = e - s
    sum_x = length * (s + e - 1) / 2
    sum_xx = (e - 1) * e * (2 * e - 1) / 6 - (s - 1) * s * (2 * s - 1) / 6

    def average(values):
        return np.bincount(labels, weights=values, minlength=n) / area

    mx, my = average(sum_x), average(length * y)
    vx = average(sum_xx) - mx * mx + 1 / 12
    vy = average(length * y * y) - my * my + 1 / 12
    xy = average(sum_x * y) - mx * my
    spread = np.sqrt((vx - vy) ** 2 + 4 * xy * xy)
    major = (vx + vy + spread) / 2
    minor = np.maximum((vx + vy - spread) / 2, 1 / 12)
    elongation = np.sqrt(np.maximum(major, minor) / minor)
    extent = area / (width * height)
    keep = np.ones(n, dtype=bool)
    if config.geometry:
        keep &= area >= config.min_area
        if config.max_area:
            keep &= area <= config.max_area
        if config.max_length:
            keep &= np.maximum(width, height) <= config.max_length
        if config.max_elongation:
            keep &= elongation <= config.max_elongation
        keep &= extent >= config.min_extent
    result = np.zeros_like(raw)
    for y, s, e, label in zip(yy, start, end, labels):
        if keep[label]:
            result[y, s:e] = True
    regions = dict(id=np.arange(1, n + 1), area=area, x=min_x, y=min_y,
                   width=width, height=height, elongation=elongation, extent=extent, kept=keep)
    summary = dict(raw_pixels=int(raw.sum()), closed_pixels=int(closed.sum()),
                   pixels=int(result.sum()), components_before=n, components_after=int(keep.sum()))
    return result, summary, regions


def save_regions(regions, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(regions)
        for values in zip(*regions.values()):
            writer.writerow(values)
