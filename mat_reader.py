"""Чтение MATLAB MAT-файлов с гиперспектральным кубом [Y, X, K]."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MATConfig:
    """Метаданные выбранного куба и связанной эталонной разметки."""

    variable: str
    axis_order: str
    y_size: int
    x_size: int
    k_size: int
    dtype: np.dtype
    ground_truth_variable: str | None = None

    @property
    def header_size(self) -> int:
        return 0

    @property
    def packed12(self) -> bool:
        return False

    @property
    def bits_per_sample(self) -> int:
        return np.dtype(self.dtype).itemsize * 8


@dataclass
class MATData:
    cube: np.ndarray
    config: MATConfig
    ground_truth: np.ndarray | None = None


def _resolve_axis_order(shape, axis_order: str) -> str:
    order = str(axis_order).lower()
    if order == "auto":
        # Для типичных HSI-файлов спектральная ось короче пространственных.
        spectral_axis = min(range(3), key=lambda index: int(shape[index]))
        spatial_axes = [index for index in range(3) if index != spectral_axis]
        return "".join("k" if index == spectral_axis else "y" if index == spatial_axes[0] else "x"
                       for index in range(3))
    if len(order) != 3 or set(order) != {"y", "x", "k"}:
        raise ValueError("Порядок осей MAT должен быть auto или перестановкой yxk (например, yxk или kyx)")
    return order


def _orient_cube(array: np.ndarray, axis_order: str) -> tuple[np.ndarray, str]:
    if array.ndim != 3:
        raise ValueError("Выбранная переменная MAT не является трёхмерным массивом")
    order = _resolve_axis_order(array.shape, axis_order)
    axes = tuple(order.index(axis) for axis in "yxk")
    return np.transpose(array, axes=axes), order


def _numeric(array: np.ndarray) -> bool:
    return isinstance(array, np.ndarray) and array.dtype.kind in "uif" and array.dtype != np.dtype(bool)


def _name_priority(name: str, preferred: tuple[str, ...]) -> int:
    normalized = name.rsplit("/", 1)[-1].lower().replace("-", "_")
    for index, item in enumerate(preferred):
        if normalized == item:
            return index
    return len(preferred)


def _select_cube_name(entries, variable: str | None) -> str:
    """entries: iterable (name, logical_shape, numeric)."""
    candidates = [(name, tuple(shape)) for name, shape, numeric in entries
                  if numeric and len(shape) == 3 and all(int(v) > 0 for v in shape)]
    if variable:
        for name, _ in candidates:
            if name == variable or name.rsplit("/", 1)[-1] == variable:
                return name
        names = ", ".join(name for name, _ in candidates) or "нет"
        raise ValueError(f"В MAT-файле нет трёхмерной числовой переменной «{variable}». Доступные кубы: {names}")
    if not candidates:
        raise ValueError("В MAT-файле не найден трёхмерный числовой массив гиперспектральной сцены")
    preferred = ("data", "cube", "datacube", "data_cube", "hyperspectral", "hsi", "image", "img", "scene")
    candidates.sort(key=lambda item: (_name_priority(item[0], preferred), -int(np.prod(item[1])), item[0]))
    return candidates[0][0]


def _orient_ground_truth(array: np.ndarray, y_size: int, x_size: int) -> np.ndarray | None:
    if not _numeric(array) or array.ndim != 2:
        return None
    if array.shape == (y_size, x_size):
        return np.asarray(array)
    if array.shape == (x_size, y_size):
        return np.asarray(array.T)
    return None


def _select_ground_truth(entries, y_size: int, x_size: int) -> str | None:
    preferred = ("ground_truth", "groundtruth", "gt", "map", "mask", "labels", "label", "truth", "target")
    candidates = [(name, tuple(shape)) for name, shape, numeric in entries
                  if numeric and len(shape) == 2
                  and tuple(shape) in ((y_size, x_size), (x_size, y_size))
                  and _name_priority(name, preferred) < len(preferred)]
    if not candidates:
        return None
    candidates.sort(key=lambda item: (_name_priority(item[0], preferred), item[0]))
    return candidates[0][0]


def _read_scipy(path: Path, variable: str | None, axis_order: str) -> MATData:
    try:
        from scipy.io import loadmat, whosmat
    except ImportError as error:
        raise ValueError("Для чтения MAT-файлов версий 5–7.2 нужен SciPy. Выполните poetry install --with mat") from error

    info = whosmat(path)
    entries = [(name, shape, class_name not in ("cell", "struct", "char", "object"))
               for name, shape, class_name in info]
    cube_name = _select_cube_name(entries, variable)
    selected = loadmat(path, variable_names=[cube_name], squeeze_me=False, struct_as_record=False)
    raw_cube = np.asarray(selected[cube_name])
    if not _numeric(raw_cube):
        raise ValueError(f"Переменная «{cube_name}» должна содержать вещественный или целочисленный куб")
    cube, resolved_order = _orient_cube(raw_cube, axis_order)
    y_size, x_size, k_size = map(int, cube.shape)
    if y_size < 1 or x_size < 1 or y_size * x_size < 2 or k_size < 2:
        raise ValueError("Куб MAT должен содержать не менее двух пространственных пикселей и двух спектральных каналов")

    gt_name = _select_ground_truth(entries, y_size, x_size)
    ground_truth = None
    if gt_name:
        labels = loadmat(path, variable_names=[gt_name], squeeze_me=False, struct_as_record=False).get(gt_name)
        if labels is not None:
            ground_truth = _orient_ground_truth(np.asarray(labels), y_size, x_size)
            if ground_truth is None:
                gt_name = None

    config = MATConfig(cube_name, resolved_order, y_size, x_size, k_size, np.dtype(cube.dtype), gt_name)
    return MATData(np.ascontiguousarray(cube), config, ground_truth)


def _walk_hdf5(group, prefix=""):
    import h5py

    for name, item in group.items():
        path = f"{prefix}/{name}" if prefix else name
        if isinstance(item, h5py.Dataset):
            yield path, item
        elif isinstance(item, h5py.Group) and name != "#refs#":
            yield from _walk_hdf5(item, path)


def _read_hdf5(path: Path, variable: str | None, axis_order: str) -> MATData:
    try:
        import h5py
    except ImportError as error:
        raise ValueError("Для чтения MAT-файлов версии 7.3 нужен h5py. Выполните poetry install --with mat") from error

    with h5py.File(path, "r") as handle:
        datasets = list(_walk_hdf5(handle))
        entries = []
        for name, dataset in datasets:
            dtype = np.dtype(dataset.dtype)
            logical_shape = tuple(reversed(dataset.shape))
            numeric = dtype.kind in "uif" and dtype != np.dtype(bool)
            entries.append((name, logical_shape, numeric))
        cube_name = _select_cube_name(entries, variable)
        cube_dataset = dict(datasets)[cube_name]
        raw_cube = np.asarray(cube_dataset[()])
        # MATLAB v7.3 хранит размерности HDF5 в обратном порядке.
        raw_cube = np.transpose(raw_cube, axes=tuple(reversed(range(raw_cube.ndim))))
        if not _numeric(raw_cube):
            raise ValueError(f"Переменная «{cube_name}» должна содержать числовой куб")
        cube, resolved_order = _orient_cube(raw_cube, axis_order)
        y_size, x_size, k_size = map(int, cube.shape)
        if y_size < 1 or x_size < 1 or y_size * x_size < 2 or k_size < 2:
            raise ValueError("Куб MAT должен содержать не менее двух пространственных пикселей и двух спектральных каналов")

        gt_name = _select_ground_truth(entries, y_size, x_size)
        ground_truth = None
        if gt_name:
            labels = np.asarray(dict(datasets)[gt_name][()])
            labels = np.transpose(labels, axes=tuple(reversed(range(labels.ndim))))
            ground_truth = _orient_ground_truth(labels, y_size, x_size)
            if ground_truth is None:
                gt_name = None

        config = MATConfig(cube_name, resolved_order, y_size, x_size, k_size, np.dtype(cube.dtype), gt_name)
        return MATData(np.ascontiguousarray(cube), config, ground_truth)


def read_mat_cube(path: str | Path, variable: str | None = None, axis_order: str = "yxk") -> MATData:
    """Прочитать MAT-файл; куб возвращается в порядке [Y, X, K].

    Переменная выбирается по имени data/cube/image либо по максимальному объёму.
    По умолчанию ожидается порядок осей [Y, X, K]; для другого порядка его можно
    задать явно, например kyx. Для MATLAB v7.3 поддерживается HDF5-хранилище.
    Разметка gt/map/ground_truth подхватывается,
    если её двумерная геометрия совпадает с пространственной частью куба.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"MAT-файл не найден: {path}")
    axis_order = str(axis_order).lower()
    if axis_order != "auto" and (len(axis_order) != 3 or set(axis_order) != {"y", "x", "k"}):
        raise ValueError("Порядок осей MAT должен быть auto или перестановкой yxk (например, yxk или kyx)")
    with path.open("rb") as stream:
        signature = stream.read(8)
    if signature == b"\x89HDF\r\n\x1a\n":
        return _read_hdf5(path, variable, axis_order)
    try:
        return _read_scipy(path, variable, axis_order)
    except (NotImplementedError, ValueError, OSError) as scipy_error:
        # Некоторые v7.3-файлы не распознаются scipy; пробуем HDF5.
        try:
            return _read_hdf5(path, variable, axis_order)
        except (ImportError, OSError, ValueError) as hdf_error:
            if isinstance(scipy_error, ValueError) and (
                "не найден" in str(scipy_error).lower() or isinstance(scipy_error.__cause__, ImportError)
            ):
                raise scipy_error
            if isinstance(hdf_error, ValueError) and "h5py" in str(hdf_error).lower():
                raise hdf_error
            raise ValueError(f"Не удалось прочитать MAT-файл: {scipy_error}") from hdf_error
