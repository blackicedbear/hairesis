# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-level environment setup. Must run BEFORE torch initializes a device."""

from __future__ import annotations

import os
from pathlib import Path


def _vendor_hint() -> str:
    """Guess the GPU vendor without importing torch (allocator env vars must be
    set before the first device allocation)."""
    if Path("/dev/nvidiactl").exists() or Path("/dev/nvidia0").exists():
        return "nvidia"
    if Path("/dev/kfd").exists():
        return "amd"
    if Path("/dev/dri").exists():
        return "intel-or-other"
    return "none"


def configure_process_env() -> None:
    vendor = _vendor_hint()
    if vendor == "nvidia":
        # Required by cuBLAS for deterministic GEMMs (see seed_everything).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if vendor in ("nvidia", "amd"):
        # Reduces fragmentation with many differently-sized tensors (CUDA and
        # recent HIP allocators). The XPU allocator does not support it.
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # Tokenizers + forked dataloaders deadlock warnings are just noise here.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    quiet_third_party_logs()


# Import-time warnings from libraries Hairesis does not use itself. transformers
# imports torchao whenever it is installed; a CUDA build then reports kernels it
# cannot load on ROCm/XPU, and newer torch flags torchao's Enum registrations.
# Only these loggers are raised to ERROR; real errors still show.
_NOISY_LOGGERS = (
    "torchao",  # "Failed to load .../_C_cutlass_90a.abi3.so"
    "torch.utils._pytree",  # "register_constant() on Enum subclasses is deprecated"
    "torch._inductor.heuristics.template.triton",  # "ROCm origami GEMM selection is not supported"
)


def quiet_third_party_logs() -> None:
    import logging

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed all RNGs and (by default) request deterministic kernels.

    Without deterministic mode the same forward pass on Intel XPU differed run to
    run (bf16, ~1 ulp), which flipped KCRN writers at the condition safeguard.
    ``warn_only`` keeps ops without a deterministic variant working (with a warning).
    """
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed seeds the CPU and every initialized accelerator
    # (CUDA/ROCm, XPU, MPS) in current PyTorch versions.
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
