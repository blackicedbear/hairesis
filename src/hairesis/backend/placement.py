# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model placement across one or more accelerators (and optionally the CPU).

Builds the ``device_map`` / ``max_memory`` arguments for transformers /
accelerate. With several devices of the same backend (e.g. 4x H100, 2x MI300,
2x Arc), layers are spread with ``device_map="auto"``; activations move between
devices through accelerate's hooks.

CPU offload is deliberately not supported: transformers >= 5 keeps CPU-placed
layers on the ``meta`` device and streams their weights in per forward pass,
so their weights cannot be read or edited in place.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .device import Backend
from .memory import info


@dataclass(frozen=True)
class Placement:
    device_map: dict | str
    max_memory: dict | None
    devices: tuple[int, ...]

    def describe(self) -> str:
        if self.max_memory is None:
            return f"single device {self.devices[0]}"
        parts = [f"{k}: {v / 2**30:.1f} GiB" for k, v in self.max_memory.items()]
        return "spread over " + ", ".join(parts)


def _free_bytes(backend: Backend, index: int) -> int:
    dev_backend = Backend(
        backend.kind, backend.device_for(index), backend.name, backend.device_count,
        backend.runtime, backend.arch, backend.integrated, backend.extra,
    )
    return info(dev_backend).usable


def plan(
    backend: Backend,
    mode: str = "auto",
    gpus: list[int] | None = None,
    memory_fraction: float = 0.9,
) -> Placement:
    """Decide where the model goes.

    ``mode``: "auto" (spread if more than one device is selected), "single"
    (always the first selected device) or "spread" (force accelerate's auto map).
    """
    if not backend.is_accelerator:
        return Placement({"": torch.device("cpu")}, None, (0,))
    devices = tuple(gpus) if gpus else tuple(range(backend.device_count))
    bad = [d for d in devices if not 0 <= d < backend.device_count]
    if bad:
        raise ValueError(f"GPU indices {bad} do not exist (found {backend.device_count} {backend.kind} devices)")
    spread = mode == "spread" or (mode == "auto" and len(devices) > 1)
    if not spread:
        return Placement({"": backend.device_for(devices[0])}, None, devices[:1])
    max_memory: dict = {d: int(_free_bytes(backend, d) * memory_fraction) for d in devices}
    # Without a "cpu" entry, anything that does not fit ends up offloaded
    # (meta), which the loader rejects with a clear message.
    max_memory["cpu"] = 0
    return Placement("auto", max_memory, devices)


def placed_devices(model: torch.nn.Module) -> set[str]:
    """Distinct devices holding the model's parameters ('meta' means offloaded to disk)."""
    return {str(p.device) for p in model.parameters()}
