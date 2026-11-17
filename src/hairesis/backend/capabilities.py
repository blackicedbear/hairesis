# SPDX-License-Identifier: AGPL-3.0-or-later
"""Runtime capability probing (and the GPU smoke test used by ``doctor``).

Every probe is a tiny real computation on the device, so it catches broken
driver/arch combinations (e.g. a ROCm build without kernels for the GPU's
gfx target) instead of trusting version numbers.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .device import Backend


@dataclass
class Capabilities:
    smoke_ok: bool = False
    bf16: bool = False
    fp16: bool = False
    fp64: bool = False
    sdpa: bool = False
    linalg_solve: bool = False
    svd_lowrank: bool = False
    matmul_tflops_bf16: float | None = None
    errors: dict[str, str] = field(default_factory=dict)
    # Ops that work but silently run on the CPU on this backend (e.g. QR/SVD on XPU).
    cpu_fallbacks: dict[str, str] = field(default_factory=dict)

    @property
    def preferred_dtype(self) -> torch.dtype:
        if self.bf16:
            return torch.bfloat16
        if self.fp16:
            return torch.float16
        return torch.float32


def _try(caps: Capabilities, name: str, fn) -> bool:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fn()
            ok = True
        except Exception as exc:  # noqa: BLE001 - we want to record anything
            caps.errors[name] = f"{type(exc).__name__}: {exc}"[:300]
            ok = False
    for w in caught:
        msg = str(w.message)
        if "fallback" in msg.lower():
            caps.cpu_fallbacks[name] = msg.split("(Triggered")[0].strip()[:200]
    return ok


def probe(backend: Backend, benchmark: bool = False) -> Capabilities:
    from .memory import synchronize

    dev = backend.device
    caps = Capabilities()

    def smoke():
        a = torch.randn(256, 256, device=dev)
        b = (a @ a.T).sum().item()
        assert b == b  # not NaN

    caps.smoke_ok = _try(caps, "smoke", smoke)
    if not caps.smoke_ok:
        return caps

    def dtype_test(dt):
        def run():
            a = torch.randn(128, 128, device=dev, dtype=dt)
            r = (a @ a).float().abs().mean().item()
            assert r == r and r != float("inf")

        return run

    caps.bf16 = _try(caps, "bf16", dtype_test(torch.bfloat16))
    caps.fp16 = _try(caps, "fp16", dtype_test(torch.float16))
    # Intel Arc has no native FP64; Hairesis keeps all fp64 accumulation on
    # the CPU anyway, this is informational.
    caps.fp64 = _try(caps, "fp64", dtype_test(torch.float64))

    def sdpa():
        dt = caps.preferred_dtype
        q = torch.randn(1, 4, 16, 64, device=dev, dtype=dt)
        F.scaled_dot_product_attention(q, q, q, is_causal=True).sum().item()

    caps.sdpa = _try(caps, "sdpa", sdpa)

    def solve():
        a = torch.randn(64, 64, device=dev) + 64 * torch.eye(64, device=dev)
        torch.linalg.solve(a, torch.randn(64, 8, device=dev)).sum().item()

    caps.linalg_solve = _try(caps, "linalg_solve", solve)

    def svd():
        a = torch.randn(256, 128, device=dev)
        u, s, v = torch.svd_lowrank(a, q=4)
        s.sum().item()

    caps.svd_lowrank = _try(caps, "svd_lowrank", svd)

    if benchmark and caps.bf16:
        n = 4096
        a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        a @ a
        synchronize(backend)
        t0 = time.perf_counter()
        reps = 10
        for _ in range(reps):
            a @ a
        synchronize(backend)
        dt = time.perf_counter() - t0
        caps.matmul_tflops_bf16 = 2 * n**3 * reps / dt / 1e12
    return caps
