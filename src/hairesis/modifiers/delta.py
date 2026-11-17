# SPDX-License-Identifier: AGPL-3.0-or-later
"""Low-rank weight deltas: the common currency of all modifiers.

During the search, every residual writer gets a *target* that can hold a
low-rank delta ``ΔW = B @ A`` (A: [rank, in], B: [out, rank], float32):

* ``DeltaLinear`` wraps a linear layer (``nn.Linear`` or ``QuantLinear``) and
  computes ``base(x) + x @ A.T @ B.T``.
* ``ExpertSlot`` addresses one expert inside a ``PackedExperts`` tensor; the
  delta is added when transformers' eager MoE code indexes that expert.

Trial reset is free (drop A/B). Baking adds exactly ``B @ A`` to the weights.
For quantized runs the bake is done on the original full-precision checkpoint
(see ``pipeline/stream_bake.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..model import arch
from ..quant.modules import PackedExperts, QuantLinear, is_experts_module, unwrap_experts


class DeltaLinear(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.A: torch.Tensor | None = None  # [rank, in]  float32
        self.B: torch.Tensor | None = None  # [out, rank] float32

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def device(self) -> torch.device:
        return self.base.weight.device

    def dense_weight(self) -> torch.Tensor:
        """Full-precision (dequantized) weight [out, in], float32, on the device."""
        if isinstance(self.base, QuantLinear):
            return self.base.dense_weight(torch.float32)
        return self.base.weight.detach().float()

    def set_delta(self, A: torch.Tensor, B: torch.Tensor) -> None:
        self.A = A.to(self.device, torch.float32).contiguous()
        self.B = B.to(self.device, torch.float32).contiguous()

    def clear(self) -> None:
        self.A = None
        self.B = None

    @property
    def active(self) -> bool:
        return self.A is not None

    def delta(self) -> torch.Tensor | None:
        if self.A is None or self.B is None:
            return None
        return self.B @ self.A

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.A is None or self.B is None:
            return y
        return y + F.linear(F.linear(x.float(), self.A), self.B).to(y.dtype)


class ExpertSlot:
    """One expert's down projection inside a PackedExperts tensor."""

    def __init__(self, packed: PackedExperts, expert: int):
        self.packed = packed
        self.expert = expert

    @property
    def device(self) -> torch.device:
        return self.packed.device

    @property
    def out_features(self) -> int:
        return self.packed.out_in()[0]

    @property
    def in_features(self) -> int:
        return self.packed.out_in()[1]

    def dense_weight(self) -> torch.Tensor:
        return self.packed.dense_expert(self.expert, torch.float32)

    def set_delta(self, A: torch.Tensor, B: torch.Tensor) -> None:
        self.packed.deltas[self.expert] = (
            A.to(self.device, torch.float32).contiguous(),
            B.to(self.device, torch.float32).contiguous(),
        )

    def clear(self) -> None:
        self.packed.deltas.pop(self.expert, None)

    @property
    def active(self) -> bool:
        return self.expert in self.packed.deltas

    def delta(self) -> torch.Tensor | None:
        d = self.packed.deltas.get(self.expert)
        return None if d is None else d[1] @ d[0]


@dataclass
class Writer:
    layer: int
    component: str
    index: int  # position within the component (expert number for MoE)
    target: DeltaLinear | ExpertSlot


def _parent_map(model: nn.Module) -> dict[int, tuple[nn.Module, str]]:
    parents: dict[int, tuple[nn.Module, str]] = {}
    for _, parent in model.named_modules():
        for child_name, child in parent.named_children():
            parents[id(child)] = (parent, child_name)
    return parents


def install(model: nn.Module) -> list[Writer]:
    """Attach delta targets to every residual writer (idempotent)."""
    from ..quant.hf import prepare_unquantized

    prepare_unquantized(model)  # wraps packed experts of non-quantized models
    parents = _parent_map(model)
    writers: list[Writer] = []
    for li, layer in enumerate(arch.get_layers(model)):
        for comp, mods in arch.get_layer_writers(layer).items():
            idx = 0
            for mod in mods:
                if is_experts_module(mod):
                    packed = mod.down_proj
                    assert isinstance(packed, PackedExperts)
                    for e in range(packed.num_experts):
                        writers.append(Writer(li, comp, idx, ExpertSlot(packed, e)))
                        idx += 1
                    continue
                parent, name = parents[id(mod)]
                if isinstance(parent, DeltaLinear):
                    wrapper = parent
                    parent, name = parents[id(wrapper)]
                else:
                    wrapper = DeltaLinear(mod)
                    setattr(parent, name, wrapper)
                grand = parents.get(id(parent))
                if grand is not None and "shared" in grand[1]:
                    writers.append(Writer(li, comp, arch.SHARED_EXPERT_INDEX, wrapper))
                else:
                    writers.append(Writer(li, comp, idx, wrapper))
                    idx += 1
    return writers


def reset(writers: list[Writer]) -> None:
    for w in writers:
        w.target.clear()


@torch.no_grad()
def bake(model: nn.Module) -> int:
    """Merge all active deltas into the (unquantized) weights and remove the wrappers.

    Returns the number of modified matrices (experts counted individually).
    Quantized models cannot be baked in memory; use the streaming bake.
    """
    parents = _parent_map(model)
    changed = 0
    for _, module in list(model.named_modules()):
        if isinstance(module, DeltaLinear):
            delta = module.delta()
            base = module.base
            if delta is not None:
                if isinstance(base, QuantLinear):
                    raise RuntimeError("Cannot bake into quantized weights; use the streaming checkpoint bake.")
                merged = base.weight.data.float() + delta.to(base.weight.device)
                base.weight.data.copy_(merged.to(base.weight.dtype))
                changed += 1
            parent, name = parents[id(module)]
            setattr(parent, name, base)
        elif is_experts_module(module):
            changed += unwrap_experts(module, merge_deltas=True)
    return changed
