# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prompt datasets (pinned revisions supported)."""

from __future__ import annotations

from datasets import load_dataset

from .config import DatasetSpec


def load_prompts(spec: DatasetSpec) -> list[str]:
    ds = load_dataset(spec.dataset, spec.config, split=spec.split, revision=spec.revision)
    if spec.column not in ds.column_names:
        raise ValueError(f"Column {spec.column!r} not in {spec.dataset} (columns: {ds.column_names})")
    return [str(x) for x in ds[spec.column]]
