"""Выбор вычислительного бэкенда и ограниченное распараллеливание NumPy."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os


def cpu_worker_count(requested=None, *, limit=4):
    """Безопасное число потоков для машины с ограниченной RAM."""
    if requested is None:
        logical = os.cpu_count() or 2
        return max(1, min(limit, logical // 2 or 1))
    if isinstance(requested, bool) or not isinstance(requested, int) or not 1 <= requested <= 32:
        raise ValueError("Число рабочих потоков должно быть целым от 1 до 32")
    return min(requested, limit)


def parallel_map(function, items, workers):
    """Параллельное отображение с ограниченным числом одновременно хранимых результатов."""
    iterator = iter(items)
    if workers <= 1:
        for item in iterator:
            yield function(item)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rww-cpu") as pool:
        pending = deque()
        for _ in range(workers):
            try:
                pending.append(pool.submit(function, next(iterator)))
            except StopIteration:
                break
        while pending:
            future = pending.popleft()
            yield future.result()
            try:
                pending.append(pool.submit(function, next(iterator)))
            except StopIteration:
                pass


@lru_cache(maxsize=1)
def cupy_module():
    """Вернуть CuPy только при реально доступном CUDA-устройстве."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        cp.cuda.Device(0).use()
        return cp
    except Exception:
        return None


def resolve_backend(requested="auto", *, pixels=0):
    if requested not in ("auto", "cpu", "gpu"):
        raise ValueError("Вычислитель должен быть auto, cpu или gpu")
    cp = cupy_module()
    if requested == "gpu":
        if cp is None:
            raise ValueError(
                "GPU недоступен: установите совместимую версию CuPy и драйвер NVIDIA. "
                "Проверьте nvidia-smi и инструкцию по установке в README."
            )
        return "gpu", cp
    if requested == "auto" and cp is not None and pixels >= 65_536:
        return "gpu", cp
    return "cpu", None


def compute_info():
    """Информация для интерфейса; отсутствие CuPy не мешает работе CPU."""
    info = {
        "cpu_logical_cores": os.cpu_count() or 1,
        "cpu_workers": cpu_worker_count(),
        "gpu_available": False,
        "gpu_name": None,
        "gpu_memory_free_mb": None,
        "gpu_memory_total_mb": None,
    }
    cp = cupy_module()
    if cp is None:
        return info
    try:
        device = cp.cuda.Device(0)
        properties = cp.cuda.runtime.getDeviceProperties(device.id)
        name = properties.get("name", "NVIDIA GPU")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        free, total = cp.cuda.runtime.memGetInfo()
        info.update(
            gpu_available=True,
            gpu_name=str(name),
            gpu_memory_free_mb=round(free / 1024**2),
            gpu_memory_total_mb=round(total / 1024**2),
        )
    except Exception:
        pass
    return info
