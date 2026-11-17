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
    if vendor in ("nvidia", "amd"):
        # Reduces fragmentation with many differently-sized tensors (CUDA and
        # recent HIP allocators). The XPU allocator does not support it.
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # Tokenizers + forked dataloaders deadlock warnings are just noise here.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def seed_everything(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed seeds the CPU and every initialized accelerator
    # (CUDA/ROCm, XPU, MPS) in current PyTorch versions.
    torch.manual_seed(seed)
