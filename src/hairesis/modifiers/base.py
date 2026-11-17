# SPDX-License-Identifier: AGPL-3.0-or-later
"""Modifier plugin interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import optuna
import torch

from .delta import Writer, reset


class Modifier(ABC):
    """A method that edits residual writers via low-rank deltas.

    Life cycle: ``suggest`` -> ``apply`` -> (scoring) -> ``reset`` per trial.

    ``delta_for`` must be a pure function of (weight, writer identity, params):
    the streaming bake calls it again on the *full-precision* checkpoint
    weights, possibly in a different order than ``apply``.
    """

    name: str = "modifier"

    def __init__(self, writers: list[Writer]):
        self.writers = writers

    @abstractmethod
    def suggest(self, trial: optuna.Trial) -> dict[str, Any]: ...

    @abstractmethod
    def delta_for(
        self, W: torch.Tensor, layer: int, component: str, index: int, params: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Low-rank delta (A [r, in], B [out, r]) for weight W [out, in] (float32), or None."""

    @torch.no_grad()
    def apply(self, params: dict[str, Any]) -> int:
        """Set deltas on all writers. Returns the number of edited matrices."""
        n = 0
        for w in self.writers:
            if not self.affects(w.layer, w.component, params):
                continue
            ab = self.delta_for(w.target.dense_weight(), w.layer, w.component, w.index, params)
            if ab is not None:
                w.target.set_delta(*ab)
                n += 1
        return n

    def affects(self, layer: int, component: str, params: dict[str, Any]) -> bool:
        """Cheap pre-check so unaffected writers are not dequantized."""
        return True

    def reset(self) -> None:
        reset(self.writers)
