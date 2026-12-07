"""Shared benchmark telemetry, latency percentile, RSS memory, and host environment utilities.

Provides HTTP-independent measurement helpers shared across all 7 MicroLLM benchmark
modules without importing `microllm.server`, `fastapi`, `starlette`, or `uvicorn`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
import platform
import socket
import sys
from typing import Any, Sequence

import numpy as np
import scipy


def compute_latency_percentiles(
    latencies_ms: Sequence[float],
    *,
    decimals: int = 3,
) -> dict[str, float]:
    """Compute summary latency percentiles and mean in milliseconds.

    Returns a dictionary containing `count`, `min_ms`, `p50_ms`, `p90_ms`, `p95_ms`,
    `p99_ms`, `max_ms`, and `mean_ms`, all rounded to `decimals` places.
    """
    arr = np.asarray(list(latencies_ms), dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0.0,
            "min_ms": 0.0,
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
            "mean_ms": 0.0,
        }
    return {
        "count": float(arr.size),
        "min_ms": round(float(np.min(arr)), decimals),
        "p50_ms": round(float(np.percentile(arr, 50)), decimals),
        "p90_ms": round(float(np.percentile(arr, 90)), decimals),
        "p95_ms": round(float(np.percentile(arr, 95)), decimals),
        "p99_ms": round(float(np.percentile(arr, 99)), decimals),
        "max_ms": round(float(np.max(arr)), decimals),
        "mean_ms": round(float(np.mean(arr)), decimals),
    }


def compute_throughput_qps(
    total_items: int,
    elapsed_ms: float,
    *,
    decimals: int = 1,
) -> float:
    """Compute throughput in items per second given total items and elapsed milliseconds."""
    if total_items <= 0 or elapsed_ms <= 0.0:
        return 0.0
    return round(float(total_items) / (float(elapsed_ms) / 1000.0), decimals)


def measure_process_rss_mb() -> float:
    """Retrieve current process resident set size (RSS) memory in megabytes."""
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        val = round(float(proc.memory_info().rss) / (1024.0 * 1024.0), 2)
        if val > 0.0:
            return val
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32")
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                val = round(float(counters.WorkingSetSize) / (1024.0 * 1024.0), 2)
                if val > 0.0:
                    return val
        except Exception:
            pass
    else:
        try:
            import resource

            rusage = resource.getrusage(resource.RUSAGE_SELF)
            val = (
                round(float(rusage.ru_maxrss) / (1024.0 * 1024.0), 2)
                if sys.platform == "darwin"
                else round(float(rusage.ru_maxrss) / 1024.0, 2)
            )
            if val > 0.0:
                return val
        except Exception:
            pass

    try:
        import tracemalloc

        if not tracemalloc.is_tracing():
            tracemalloc.start()
        _cur, peak = tracemalloc.get_traced_memory()
        return round(float(peak) / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def collect_host_environment() -> dict[str, Any]:
    """Collect reproducible host hardware, OS, and Python runtime telemetry."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu_architecture": platform.machine(),
        "processor": platform.processor() or "x86_64/ARM64 CPU",
        "cpu_count_logical": os.cpu_count() or 1,
        "hostname": socket.gethostname(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "compute_device": "CPU Only (0% GPU / 0% NPU)",
    }


__all__ = [
    "collect_host_environment",
    "compute_latency_percentiles",
    "compute_throughput_qps",
    "measure_process_rss_mb",
]
