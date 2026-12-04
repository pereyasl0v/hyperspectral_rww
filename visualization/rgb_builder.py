from __future__ import annotations

import numpy as np


def rgb_indices(k_size: int, wavelength_min_nm: float, wavelength_max_nm: float) -> tuple[int, ...]:
    """Индексы ближайших к R, G и B каналов в порядке компонент изображения."""
    wavelengths = np.linspace(wavelength_min_nm, wavelength_max_nm, k_size)
    return tuple(int(np.argmin(np.abs(wavelengths - target))) for target in (650, 550, 450))


def build_rgb_image(
    cube: np.ndarray,
    wavelength_min_nm: float,
    wavelength_max_nm: float,
) -> np.ndarray:
    """
    Построить RGB из гиперспектрального куба [Y, X, K].

    Каналы RGB выбираются как ближайшие спектральные каналы
    к 450 нм (B), 550 нм (G) и 650 нм (R).
    """

    cube = np.asarray(cube)

    if cube.ndim != 3:
        raise ValueError(
            f"Ожидался cube [Y, X, K], получено {cube.shape}"
        )

    y_size, x_size, k_size = cube.shape

    if k_size < 2:
        raise ValueError("Количество спектральных каналов должно быть >= 2")

    if wavelength_min_nm >= wavelength_max_nm:
        raise ValueError(
            "Минимальная длина волны должна быть меньше максимальной"
        )

    red_channel, green_channel, blue_channel = rgb_indices(k_size, wavelength_min_nm, wavelength_max_nm)

    # Формируем RGB.
    red = cube[:, :, red_channel]
    green = cube[:, :, green_channel]
    blue = cube[:, :, blue_channel]

    rgb = np.stack(
        [red, green, blue],
        axis=-1,
    )

    # Контроль.
    expected_shape = (y_size, x_size, 3)

    if rgb.shape != expected_shape:
        raise RuntimeError(
            f"Получена неправильная форма RGB: {rgb.shape}, "
            f"ожидалось {expected_shape}"
        )

    return rgb