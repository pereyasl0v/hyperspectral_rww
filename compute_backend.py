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


_CUPY_ERROR = None


@lru_cache(maxsize=1)
def cupy_module():
    """Вернуть CuPy только если устройство и компиляция простого CUDA-ядра работают."""
    global _CUPY_ERROR
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            _CUPY_ERROR = "CUDA-устройство не обнаружено"
            return None
        cp.cuda.Device(0).use()
        # Одного getDeviceCount недостаточно: NVRTC может не находить заголовки.
        # Пробная операция проверяет тот же JIT-путь, который нужен алгоритмам анализа.
        probe = cp.asarray([1.0, 2.0], dtype=cp.float32)
        result = probe + cp.float32(1.0)
        cp.cuda.get_current_stream().synchronize()
        if tuple(float(value) for value in cp.asnumpy(result)) != (2.0, 3.0):
            raise RuntimeError("Пробная операция CUDA вернула неверный результат")
        _CUPY_ERROR = None
        return cp
    except Exception as error:
        _CUPY_ERROR = f"{type(error).__name__}: {error}"[:500]
        return None


def cupy_error():
    """Причина, по которой GPU не прошла проверку готовности."""
    return _CUPY_ERROR


def resolve_backend(requested="auto", *, pixels=0):
    if requested not in ("auto", "cpu", "gpu"):
        raise ValueError("Вычислитель должен быть auto, cpu или gpu")
    cp = cupy_module()
    if requested == "gpu":
        if cp is None:
            reason = cupy_error()
            message = (
                "GPU недоступен для вычислений: CuPy не прошёл проверку CUDA-ядра. "
                "Проверьте cupy.show_config(), заголовки CuPy/CUDA и инструкцию README."
            )
            if reason:
                message += f" Причина: {reason}"
            raise ValueError(message)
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
        "gpu_error": None,
    }
    cp = cupy_module()
    if cp is None:
        info["gpu_error"] = cupy_error()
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
