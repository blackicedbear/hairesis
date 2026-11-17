# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bake the selected trial into the weights and save a Hugging Face checkpoint."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from rich.console import Console

from ..backend import Backend
from ..model.loader import LoadedModel
from ..modifiers import delta

console = Console()

_PACKAGES = ("hairesis", "torch", "transformers", "accelerate", "optuna", "datasets", "pydantic-settings")


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for p in _PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def save(
    lm: LoadedModel,
    out_dir: Path,
    backend: Backend,
    report: dict[str, Any],
) -> Path:
    """Bake active deltas into the weights (in place!) and save.

    After this call the in-memory model is the edited model without wrappers.
    """
    n = delta.bake(lm.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"Baked {n} matrices. Saving to [bold]{out_dir}[/] ...")
    lm.model.save_pretrained(out_dir, max_shard_size="5GB")
    lm.tokenizer.save_pretrained(out_dir)
    full_report = {
        "tool": "hairesis",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": {"kind": backend.kind, "name": backend.name, "arch": backend.arch, "runtime": backend.runtime},
        "versions": versions(),
        **report,
    }
    (out_dir / "hairesis_report.json").write_text(json.dumps(full_report, indent=2, default=str))
    return out_dir
