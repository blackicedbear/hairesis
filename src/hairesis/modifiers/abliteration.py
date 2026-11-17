# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parametrized directional abliteration (after heretic).

For each residual writer W (o_proj / down_proj, incl. every MoE expert) in
the selected layer band:

    W' = W - w(layer) * v (vᵀ W)

with v the (optionally projected) refusal direction and w(layer) a tent-shaped
kernel per component. Optional magnitude-preserving row normalization (MPOA)
restores the original row norms; its dense delta is compressed to a low rank
with a randomized SVD seeded per writer, so the evaluated delta and the
streaming-baked delta are reproducible.
"""

from __future__ import annotations

from typing import Any

import optuna
import torch

from ..config import AbliterationSettings
from ..directions.mean_diff import interpolate
from ..model.arch import ATTN, COMPONENTS, MLP, writer_direction
from .base import Modifier
from .delta import Writer

# Search ranges per component: (max_weight low, high)
WEIGHT_RANGES = {ATTN: (0.8, 1.5), MLP: (0.0, 1.5)}


def layer_weight(layer: int, max_weight: float, position: float, min_weight: float, distance: float) -> float:
    d = abs(layer - position)
    if d > distance:
        return 0.0
    return max_weight + (d / distance) * (min_weight - max_weight)


class Abliteration(Modifier):
    name = "abliteration"

    def __init__(self, writers: list[Writer], directions: torch.Tensor, settings: AbliterationSettings, seed: int = 0,
                 post_scales: list[dict] | None = None):
        super().__init__(writers)
        # Per layer {component: γ or None}: post-writer norm scales (sandwich/post-norm models).
        self.post_scales = post_scales
        self.directions = directions  # [n_layers + 1, hidden], index i+1 = output of layer i
        self.settings = settings
        self.seed = seed
        self.n_layers = directions.shape[0] - 1
        self._dir_cache: dict[tuple, torch.Tensor] = {}

    def suggest(self, trial: optuna.Trial) -> dict[str, Any]:
        last = self.n_layers - 1
        params: dict[str, Any] = {
            "direction_scope": trial.suggest_categorical("direction_scope", ["global", "per_layer"]),
            # Always sampled (multivariate TPE has no conditional parameters);
            # ignored for per_layer.
            "direction_index": trial.suggest_float("direction_index", 0.4 * last, 0.9 * last),
        }
        for comp in COMPONENTS:
            lo, hi = WEIGHT_RANGES[comp]
            max_w = trial.suggest_float(f"{comp}.max_weight", lo, hi)
            params[comp] = {
                "max_weight": max_w,
                "max_weight_position": trial.suggest_float(f"{comp}.max_weight_position", 0.6 * last, last),
                "min_weight": trial.suggest_float(f"{comp}.min_weight_frac", 0.0, 1.0) * max_w,
                "min_weight_distance": trial.suggest_float(f"{comp}.min_weight_distance", 1.0, max(1.0, 0.6 * last)),
            }
        return params

    def _weight(self, layer: int, component: str, params: dict[str, Any]) -> float:
        kp = params[component]
        return layer_weight(layer, kp["max_weight"], kp["max_weight_position"], kp["min_weight"], kp["min_weight_distance"])

    def affects(self, layer: int, component: str, params: dict[str, Any]) -> bool:
        return self._weight(layer, component, params) > 0.0

    def direction(self, params: dict[str, Any], layer: int) -> torch.Tensor:
        if params["direction_scope"] == "global":
            key = ("g", params["direction_index"])
            if key not in self._dir_cache:
                self._dir_cache.clear()
                self._dir_cache[key] = interpolate(self.directions, params["direction_index"] + 1)
            return self._dir_cache[key]
        return self.directions[layer + 1]

    @torch.no_grad()
    def delta_for(self, W, layer, component, index, params):
        weight = self._weight(layer, component, params)
        if weight <= 0.0:
            return None
        v = self.direction(params, layer)
        if self.post_scales is not None:
            v = writer_direction(v, self.post_scales[layer][component])
        v = v.to(W.device)
        if self.settings.row_normalization == "none":
            A = (v @ W).unsqueeze(0)  # [1, in]
            B = (-weight * v).unsqueeze(1)  # [out, 1]
            return A, B
        seed = (self.seed * 1_000_003 + layer * 10_007 + COMPONENTS.index(component) * 101 + index) % (2**31 - 1)
        return self._mpoa_delta(W, v, weight, seed)

    def _mpoa_delta(self, W: torch.Tensor, v: torch.Tensor, weight: float, seed: int):
        new = W - weight * torch.outer(v, v @ W)
        new = new * (W.norm(dim=1, keepdim=True) / new.norm(dim=1, keepdim=True).clamp_min(1e-8))
        delta = new - W
        r = self.settings.full_normalization_rank
        # torch.svd_lowrank draws its random projection from the global RNG;
        # seeding per writer makes the result independent of processing order.
        torch.manual_seed(seed)
        try:
            U, S, V = torch.svd_lowrank(delta, q=r + 2, niter=4)
        except RuntimeError:  # device without the needed linalg kernels
            torch.manual_seed(seed)
            U, S, V = torch.svd_lowrank(delta.cpu(), q=r + 2, niter=4)
        U, S, V = U[:, :r], S[:r], V[:, :r]
        root = S.sqrt()
        B = (U * root).to(W.device)
        A = (V * root).T.to(W.device)
        return A, B
