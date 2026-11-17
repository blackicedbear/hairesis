# SPDX-License-Identifier: AGPL-3.0-or-later
"""Accelerator detection.

This package (``hairesis.backend``) is the ONLY place in Hairesis that may
contain vendor-specific code (``torch.cuda``, ``torch.xpu``, ``torch.mps``,
``torch.version.hip``, device strings like ``"cuda"``). Everything else talks
to :class:`Backend`. ``tests/test_vendor_isolation.py`` enforces this.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from functools import lru_cache

import torch

KINDS = ("cuda", "rocm", "xpu", "mps", "cpu")


@dataclass(frozen=True)
class Backend:
    kind: str  # one of KINDS
    device: torch.device
    name: str
    device_count: int
    runtime: str  # e.g. "CUDA 13.0", "HIP 7.15", "XPU", ""
    arch: str = ""  # e.g. "gfx1151", "sm_90", ""
    integrated: bool = False  # shares memory with the CPU (APU / iGPU / Apple)
    extra: dict = field(default_factory=dict)

    @property
    def is_accelerator(self) -> bool:
        return self.kind != "cpu"

    @property
    def torch_device_type(self) -> str:
        """The device type string torch uses (ROCm masquerades as 'cuda')."""
        return self.device.type

    def device_for(self, index: int) -> torch.device:
        return torch.device(self.torch_device_type, index) if self.is_accelerator else torch.device("cpu")

    def describe(self) -> str:
        bits = [self.kind.upper(), self.name]
        if self.arch:
            bits.append(self.arch)
        if self.runtime:
            bits.append(self.runtime)
        if self.integrated:
            bits.append("unified memory")
        return " | ".join(bits)


def _cuda_like(index: int) -> Backend:
    props = torch.cuda.get_device_properties(index)
    hip = getattr(torch.version, "hip", None)
    if hip:
        kind, runtime = "rocm", f"HIP {hip}"
        arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
    else:
        kind, runtime = "cuda", f"CUDA {torch.version.cuda}"
        arch = f"sm_{props.major}{props.minor}"
    return Backend(
        kind=kind,
        device=torch.device("cuda", index),
        name=props.name,
        device_count=torch.cuda.device_count(),
        runtime=runtime,
        arch=arch,
        integrated=bool(getattr(props, "is_integrated", False)),
    )


def _xpu(index: int) -> Backend:
    props = torch.xpu.get_device_properties(index)
    return Backend(
        kind="xpu",
        device=torch.device("xpu", index),
        name=getattr(props, "name", "Intel XPU"),
        device_count=torch.xpu.device_count(),
        runtime=f"XPU driver {getattr(props, 'driver_version', '?')}",
        # XPU reports the architecture as an opaque integer code; omit it.
        arch="" if str(getattr(props, "architecture", "")).isdigit() else str(getattr(props, "architecture", "") or ""),
        # Intel iGPUs report has_fp64=False and share system RAM; discrete Arc
        # cards do not expose an "integrated" flag, so use the device type hint.
        integrated="integrated" in str(getattr(props, "type", "")).lower(),
        extra={"has_fp64": bool(getattr(props, "has_fp64", False))},
    )


def _mps() -> Backend:
    return Backend(
        kind="mps",
        device=torch.device("mps"),
        name=f"Apple {platform.machine()}",
        device_count=1,
        runtime="Metal",
        integrated=True,
    )


def _cpu() -> Backend:
    return Backend(
        kind="cpu",
        device=torch.device("cpu"),
        name=platform.processor() or platform.machine(),
        device_count=1,
        runtime="",
    )


def _available(kind: str) -> bool:
    if kind in ("cuda", "rocm"):
        if not torch.cuda.is_available():
            return False
        is_hip = bool(getattr(torch.version, "hip", None))
        return is_hip == (kind == "rocm")
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    if kind == "mps":
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    return kind == "cpu"


@lru_cache(maxsize=None)
def detect(prefer: str | None = None, index: int = 0) -> Backend:
    """Detect the accelerator to use.

    ``prefer`` (or the ``HAIRESIS_DEVICE`` environment variable) forces a kind,
    e.g. ``"cpu"`` for tests. Otherwise the order is CUDA/ROCm, XPU, MPS, CPU.
    """
    prefer = (prefer or os.environ.get("HAIRESIS_DEVICE") or "").strip().lower() or None
    if prefer is not None:
        if prefer not in KINDS:
            raise ValueError(f"Unknown device kind {prefer!r}; expected one of {KINDS}")
        if not _available(prefer):
            raise RuntimeError(f"Requested device kind {prefer!r} is not available in this PyTorch build")
        order = [prefer]
    else:
        order = ["cuda", "rocm", "xpu", "mps", "cpu"]

    for kind in order:
        if not _available(kind):
            continue
        if kind in ("cuda", "rocm"):
            return _cuda_like(index)
        if kind == "xpu":
            return _xpu(index)
        if kind == "mps":
            return _mps()
        return _cpu()
    return _cpu()
