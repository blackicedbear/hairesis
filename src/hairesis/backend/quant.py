# SPDX-License-Identifier: AGPL-3.0-or-later
"""Quantized-loading backends and weight access.

Hairesis' own weight-only formats (``hairesis.quant``: int8, nf4) are pure
PyTorch and work on every backend. This module only probes the optional vendor
libraries (bitsandbytes, torchao) that may later provide faster fused kernels.
No module outside ``hairesis.backend`` may import bitsandbytes.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import torch

from .device import Backend


@dataclass(frozen=True)
class QuantSupport:
    bitsandbytes: bool
    torchao: bool

    @property
    def best(self) -> str:
        if self.bitsandbytes:
            return "bitsandbytes"
        if self.torchao:
            return "torchao"
        return "none"


def probe(backend: Backend) -> QuantSupport:
    bnb_ok = False
    if importlib.util.find_spec("bitsandbytes") is not None and backend.is_accelerator:
        try:
            import bitsandbytes as bnb  # noqa: F401
            import bitsandbytes.functional as bnbF

            w = torch.randn(64, 64, device=backend.device, dtype=torch.float16)
            q, state = bnbF.quantize_4bit(w)
            bnbF.dequantize_4bit(q, state).sum().item()
            bnb_ok = True
        except Exception:
            bnb_ok = False
    torchao_ok = importlib.util.find_spec("torchao") is not None
    return QuantSupport(bitsandbytes=bnb_ok, torchao=torchao_ok)
