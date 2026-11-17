# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device-agnostic memory management.

Prefers the vendor-neutral ``torch.accelerator`` API (PyTorch >= 2.9) and
falls back to the per-vendor modules where needed.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass

import psutil
import torch

from .device import Backend


@dataclass(frozen=True)
class MemoryInfo:
    free: int
    total: int
    allocated: int
    host_available: int
    unified: bool

    @property
    def usable(self) -> int:
        """Bytes realistically usable for model weights + activations.

        On unified-memory systems (APUs, Apple), the GPU budget and system RAM
        are the same pool, so the smaller of both numbers is what is left.
        """
        if self.unified:
            return min(self.free, self.host_available)
        return self.free


def _accel_api():
    acc = getattr(torch, "accelerator", None)
    return acc if acc is not None and hasattr(acc, "get_memory_info") else None


def info(backend: Backend) -> MemoryInfo:
    host = psutil.virtual_memory()
    if backend.kind == "cpu":
        return MemoryInfo(host.available, host.total, 0, host.available, True)

    acc = _accel_api()
    idx = backend.device.index or 0
    free = total = allocated = None
    if acc is not None:
        try:
            free, total = acc.get_memory_info(idx)
            allocated = acc.memory_allocated(idx)
        except Exception:
            free = None
    if free is None:
        if backend.kind in ("cuda", "rocm"):
            free, total = torch.cuda.mem_get_info(idx)
            allocated = torch.cuda.memory_allocated(idx)
        elif backend.kind == "xpu":
            total = torch.xpu.get_device_properties(idx).total_memory
            allocated = torch.xpu.memory_allocated(idx)
            try:
                free, total = torch.xpu.mem_get_info(idx)
            except Exception:
                free = total - torch.xpu.memory_reserved(idx)
        elif backend.kind == "mps":
            total = torch.mps.recommended_max_memory()
            allocated = torch.mps.current_allocated_memory()
            free = max(0, total - torch.mps.driver_allocated_memory())
    return MemoryInfo(int(free), int(total), int(allocated or 0), host.available, backend.integrated)


def empty_cache(backend: Backend) -> None:
    gc.collect()
    if backend.kind == "cpu":
        return
    acc = getattr(torch, "accelerator", None)
    if acc is not None and hasattr(acc, "empty_cache"):
        acc.empty_cache()
    elif backend.kind in ("cuda", "rocm"):
        torch.cuda.empty_cache()
    elif backend.kind == "xpu":
        torch.xpu.empty_cache()
    elif backend.kind == "mps":
        torch.mps.empty_cache()


def synchronize(backend: Backend) -> None:
    if backend.kind == "cpu":
        return
    acc = getattr(torch, "accelerator", None)
    if acc is not None and hasattr(acc, "synchronize"):
        acc.synchronize()
    elif backend.kind in ("cuda", "rocm"):
        torch.cuda.synchronize()
    elif backend.kind == "xpu":
        torch.xpu.synchronize()
    elif backend.kind == "mps":
        torch.mps.synchronize()


def peak_allocated(backend: Backend) -> int:
    if backend.kind == "cpu":
        return 0
    acc = getattr(torch, "accelerator", None)
    try:
        if acc is not None and hasattr(acc, "max_memory_allocated"):
            return int(acc.max_memory_allocated(backend.device.index or 0))
    except Exception:
        pass
    return 0


def is_oom(exc: BaseException) -> bool:
    """True if ``exc`` is an out-of-memory error on any backend."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "ur_result_error_out_of_device_memory" in msg


def fmt_bytes(n: int) -> str:
    return f"{n / 2**30:.1f} GiB"
