# SPDX-License-Identifier: AGPL-3.0-or-later
"""On-disk cache for expensive intermediate results.

Everything a run computes before the first trial (batch size, residual means,
KL baseline, baseline refusals, KCRN/Diode fits) costs many forward passes;
on a large model in the cloud that is tens of minutes. Results are stored
under a key that hashes everything they depend on (model + revision,
quantization, dtype, chat format, data, relevant settings, hardware kind,
Hairesis cache schema), so a restarted, preempted or extended run reuses them
and any change of an input recomputes them.

Files are written atomically and loaded with ``torch.load(weights_only=True)``
(plain tensors, numbers, strings, lists and dicts only).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from rich.console import Console

console = Console()

SCHEMA = 1  # bump when the meaning or layout of cached artifacts changes


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


class ArtifactCache:
    def __init__(self, root: str | Path | None, base_key: dict[str, Any], enabled: bool = True):
        self.enabled = bool(enabled and root)
        self.base_key = {"schema": SCHEMA, **base_key}
        self.root = Path(root) if root else None
        self.hits: list[str] = []
        self.misses: list[str] = []

    def path(self, name: str, extra: dict[str, Any]) -> Path:
        assert self.root is not None
        model = str(self.base_key.get("model", "model")).strip("/").replace("/", "--")
        return self.root / model / f"{name}-{digest({**self.base_key, 'artifact': name, **extra})}.pt"

    def get_or_compute(self, name: str, extra: dict[str, Any], compute: Callable[[], Any]) -> Any:
        if not self.enabled:
            return compute()
        p = self.path(name, extra)
        if p.exists():
            try:
                value = torch.load(p, map_location="cpu", weights_only=True)
                self.hits.append(name)
                console.print(f"  [dim]cache hit: {name}[/]")
                return value
            except Exception as exc:  # noqa: BLE001 - corrupt/partial file: recompute
                console.print(f"  [yellow]cache entry {p.name} unreadable ({type(exc).__name__}); recomputing[/]")
        value = compute()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        torch.save(value, tmp)
        os.replace(tmp, p)
        self.misses.append(name)
        return value

    def summary(self) -> str:
        if not self.enabled:
            return "cache disabled"
        return f"cache: {len(self.hits)} hit(s) {self.hits or ''}, {len(self.misses)} computed {self.misses or ''}"
