# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refusal directions from mean activation differences."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def refusal_directions(bad_means: torch.Tensor, good_means: torch.Tensor, projected: bool = True) -> torch.Tensor:
    """Per-layer unit refusal directions, [n_residuals, hidden] float32.

    ``projected=True`` removes the component along the (normalized) harmless
    mean so the edit does not shrink the "normal" activation direction
    (projected abliteration, as in heretic).
    """
    diff = bad_means.double() - good_means.double()
    directions = F.normalize(diff, dim=-1)
    if projected:
        g = F.normalize(good_means.double(), dim=-1)
        directions = directions - (directions * g).sum(-1, keepdim=True) * g
        directions = F.normalize(directions, dim=-1)
    return directions.float()


def interpolate(directions: torch.Tensor, index: float) -> torch.Tensor:
    """Direction at a fractional residual index (linear interpolation, renormalized)."""
    lo = int(index)
    hi = min(lo + 1, directions.shape[0] - 1)
    frac = index - lo
    return F.normalize(torch.lerp(directions[lo], directions[hi], frac), dim=-1)
