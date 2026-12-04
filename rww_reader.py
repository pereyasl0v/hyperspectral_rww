"""Чтение RWW-контейнера."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from struct import unpack_from
import numpy as np


@dataclass(frozen=True)
class RWWConfig:
    """Геометрия и формат RAW-части RWW."""

    header_size: int = 1024
    x_size: int = 1392          # первая пространственная координата X
    k_size: int = 128           # спектральная координата K
    dtype: np.dtype = np.dtype(np.uint8)
    packed12: bool = False

    @property
    def bits_per_sample(self) -> int:
        """Разрядность одного отсчёта изображения."""
        return 12 if self.packed12 else np.dtype(self.dtype).itemsize * 8

    @property
    def elements_per_frame(self) -> int:
        return self.x_size * self.k_size

    @property
    def frame_bytes(self) -> int:
        if self.packed12:
            if self.elements_per_frame % 2:
                raise ValueError("Для упаковки двух 12-битных отсчётов требуется чётное число отсчётов в кадре")
            return self.elements_per_frame // 2 * 3
        return self.elements_per_frame * self.dtype.itemsize


def detect_config(prefix: bytes) -> RWWConfig | None:
    """Распознать 1024-байтовый заголовок по согласованным полям геометрии."""
    if len(prefix) < 32:
        return None
    header, _, _, stride, _, _, k, x = unpack_from("<8I", prefix)
    if header != 1024 or not (1 <= x <= 16_384 and 2 <= k <= 512):
        return None
    if stride == x * k:
        return RWWConfig(header, x, k)
    if (x * k) % 2 == 0 and stride == 3 * (x * k // 2):
        return RWWConfig(header, x, k, np.dtype(np.uint16), packed12=True)
    return None


def unpack_raw12(raw: bytes) -> np.ndarray:
    """Два старших байта и общий байт с младшими тетрадами (P1:P0)."""
    groups = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    pixels = np.empty((len(groups), 2), dtype=np.uint16)
    pixels[:] = groups[:, :2]
    pixels <<= 4
    pixels[:, 0] |= groups[:, 2] & 15
    pixels[:, 1] |= groups[:, 2] >> 4
    return pixels.ravel()


@dataclass
class RWWData:
    """Результат чтения RWW."""

    header: bytes
    payload: np.ndarray
    config: RWWConfig

    @property
    def y_size(self) -> int:
        """Y — вторая пространственная координата, равная числу кадров."""
        return self.payload.size // self.config.elements_per_frame


def read_rww(path: str | Path, config: RWWConfig | None = None) -> RWWData:
    """Считать RWW и вернуть служебную часть и RAW-поток."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"RWW-файл не найден: {path}")

    if config is None:
        with path.open("rb") as stream:
            config = detect_config(stream.read(32)) or RWWConfig()
    if config.x_size <= 0 or config.k_size <= 0:
        raise ValueError("Ширина и число каналов должны быть положительными")
    if config.header_size < 0:
        raise ValueError("Размер заголовка не может быть отрицательным")

    file_size = path.stat().st_size
    if file_size < config.header_size:
        raise ValueError(
            f"Размер файла ({file_size} байт) меньше заголовка "
            f"({config.header_size} байт)"
        )

    with path.open("rb") as file:
        header = file.read(config.header_size)
        raw = file.read()

    if len(raw) % config.frame_bytes != 0:
        raise ValueError(
            "RAW-область не кратна размеру полного кадра: "
            f"RAW={len(raw)} байт, кадр={config.frame_bytes} байт"
        )

    payload = unpack_raw12(raw) if config.packed12 else np.frombuffer(raw, dtype=config.dtype).copy()

    return RWWData(
        header=header,
        payload=payload,
        config=config,
    )
