# SPDX-License-Identifier: AGPL-3.0-or-later
"""Modules that run on quantized or packed weights.

``QuantLinear`` replaces ``nn.Linear`` with a weight-only quantized version.

``PackedExperts`` replaces the packed 3D expert tensors of transformers' MoE
"Experts" modules (``gate_up_proj [E, 2I, H]``, ``down_proj [E, H, I]``; or
transposed for gpt-oss). All eager expert forwards in transformers only index
these tensors per expert (``self.down_proj[expert_idx]``), so the wrapper
dequantizes (if needed) one expert at a time and adds that expert's low-rank
abliteration delta. The original forward code runs unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .formats import QTensor


class QuantLinear(nn.Module):
    """Weight-only quantized linear layer; dequantizes to the input dtype on the fly."""

    def __init__(self, in_features: int, out_features: int, bias: bool, fmt: str, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fmt = fmt
        # Placeholders with the logical shape; replaced with quantized storage
        # by the loader (see hf.py) or by `from_linear`.
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype), requires_grad=False)
        self.register_buffer("weight_scale", torch.empty(0, device=device), persistent=False)
        self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype), requires_grad=False) if bias else None

    @classmethod
    def from_linear(cls, linear: nn.Linear, fmt: str) -> QuantLinear:
        from .formats import quantize

        q = quantize(linear.weight.detach(), fmt)
        m = cls(linear.in_features, linear.out_features, linear.bias is not None, fmt, device="meta")
        m.set_quantized(q)
        if linear.bias is not None:
            m.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        return m

    def set_quantized(self, q: QTensor) -> None:
        self.weight = nn.Parameter(q.data, requires_grad=False)
        self.weight_scale = q.scale

    @property
    def qtensor(self) -> QTensor:
        return QTensor(self.fmt, self.weight.data, self.weight_scale, (self.out_features, self.in_features))

    def dense_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.qtensor.dequantize(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dense_weight(x.dtype), self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, fmt={self.fmt}"


class PackedExperts:
    """Indexable stand-in for a packed ``[E, a, b]`` expert weight.

    ``store`` is either a plain tensor (unquantized model) or a ``QTensor``.
    Deltas are kept per expert as ``(A [r, in], B [out, r])`` in the
    *(out, in)* orientation; for transposed layouts the delta is transposed
    when added.
    """

    def __init__(self, store: torch.Tensor | QTensor, transposed: bool, compute_dtype: torch.dtype):
        self.store = store
        self.transposed = transposed
        self.compute_dtype = compute_dtype
        self.deltas: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # When set, called as recorder(expert, inputs[n, in]) for every expert
        # matmul (used to capture per-expert input keys, e.g. for KCRN).
        self.recorder = None
        # Diode on MoE: one extra neuron appended to *every* expert on access.
        # role "gate_up_proj": neuron = (gate_row [H], up_row [H]); role "down_proj": neuron = down_col [H].
        self.role = "down_proj"
        self.concatenated = True  # gate_up layout: [gate; up] halves (False: interleaved rows)
        self.neuron = None

    # --- tensor-like surface used by transformers code -----------------
    @property
    def shape(self) -> torch.Size:
        return torch.Size(self.store.shape)

    @property
    def device(self) -> torch.device:
        return self.store.device

    @property
    def dtype(self) -> torch.dtype:
        return self.compute_dtype

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx) -> torch.Tensor:
        e = int(idx)
        if isinstance(self.store, QTensor):
            w = self.store.dequantize(e, dtype=self.compute_dtype)
        else:
            w = self.store[e]
        d = self.deltas.get(e)
        if d is not None:
            A, B = d
            delta = (B @ A).to(w.dtype)
            w = w + (delta.T if self.transposed else delta)
        if self.neuron is not None:
            w = self._with_neuron(w)
        if self.recorder is not None:
            return _RecordingWeight(w, self.recorder, e)
        return w

    def _with_neuron(self, w: torch.Tensor) -> torch.Tensor:
        """Append the Diode neuron to one expert's weight (same layout the bake writes)."""
        if self.transposed:  # work in (out, in) orientation
            return self._with_neuron_rows(w.T).T
        return self._with_neuron_rows(w)

    def _with_neuron_rows(self, w: torch.Tensor) -> torch.Tensor:
        if self.role == "down_proj":  # [H, I] -> [H, I+1]
            return torch.cat((w, self.neuron.to(w.device, w.dtype)[:, None]), dim=1)
        g, u = (t.to(w.device, w.dtype)[None] for t in self.neuron)
        if self.concatenated:  # [gate(I); up(I)] -> [gate(I+1); up(I+1)]
            half = w.shape[0] // 2
            return torch.cat((w[:half], g, w[half:], u), dim=0)
        return torch.cat((w, g, u), dim=0)  # interleaved gate/up rows

    # --- expert-level weight access for modifiers ----------------------
    @property
    def num_experts(self) -> int:
        return self.shape[0]

    def out_in(self) -> tuple[int, int]:
        a, b = self.shape[1], self.shape[2]
        return (b, a) if self.transposed else (a, b)

    def dense_expert(self, e: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Expert weight in (out, in) orientation, without delta."""
        if isinstance(self.store, QTensor):
            w = self.store.dequantize(e, dtype=dtype)
        else:
            w = self.store[e].to(dtype)
        return w.T if self.transposed else w

    @property
    def nbytes(self) -> int:
        if isinstance(self.store, QTensor):
            return self.store.nbytes
        return self.store.numel() * self.store.element_size()


class _RecordingWeight(torch.Tensor):
    """An expert weight that reports the input it is multiplied with.

    Handles both forms used by transformers' eager expert code:
    ``F.linear(x, W)`` (W: [out, in]) and ``x @ W`` (W: [in, out], transposed layouts).
    """

    @staticmethod
    def __new__(cls, data: torch.Tensor, recorder, expert: int):
        t = torch.Tensor._make_subclass(cls, data, False)
        t._recorder = recorder
        t._expert = expert
        return t

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        weight = None
        inp = None
        if func is F.linear:
            inp = args[0] if args else kwargs.get("input")
            weight = args[1] if len(args) > 1 else kwargs.get("weight")
        elif func in (torch.matmul, torch.Tensor.__matmul__) and len(args) == 2:
            inp, weight = args
        elif func is torch.Tensor.__rmatmul__ and len(args) == 2:
            weight, inp = args
        if isinstance(weight, cls) and isinstance(inp, torch.Tensor) and not isinstance(inp, cls):
            weight._recorder(weight._expert, inp.detach().reshape(-1, inp.shape[-1]))

        def plain(a):
            return a.as_subclass(torch.Tensor) if isinstance(a, cls) else a

        args = tuple(plain(a) for a in args)
        kwargs = {k: plain(v) for k, v in kwargs.items()}
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)


def is_experts_module(module: nn.Module) -> bool:
    """transformers >= 5 MoE experts module with packed weights."""
    return hasattr(module, "is_transposed") and hasattr(module, "down_proj") and hasattr(module, "gate_up_proj")


PACKED_PARAMS = ("gate_up_proj", "down_proj")


def make_packed(module: nn.Module, name: str, store, compute_dtype: torch.dtype) -> PackedExperts:
    p = PackedExperts(store, bool(module.is_transposed), compute_dtype)
    p.role = name
    p.concatenated = bool(getattr(module, "is_concatenated", True))
    return p


def wrap_experts(module: nn.Module, compute_dtype: torch.dtype) -> None:
    """Replace a (non-quantized) experts module's packed Parameters by PackedExperts (idempotent)."""
    for name in PACKED_PARAMS:
        current = getattr(module, name)
        if isinstance(current, PackedExperts):
            continue
        tensor = current.data if isinstance(current, nn.Parameter) else current
        del module._parameters[name]
        object.__setattr__(module, name, make_packed(module, name, tensor, compute_dtype))


def unwrap_experts(module: nn.Module, merge_deltas: bool) -> int:
    """Restore Parameters (merging deltas into plain tensors). Returns merged count."""
    merged = 0
    for name in PACKED_PARAMS:
        current = getattr(module, name)
        if not isinstance(current, PackedExperts):
            continue
        if isinstance(current.store, QTensor):
            raise RuntimeError("Cannot unwrap quantized experts; use the streaming checkpoint bake instead.")
        tensor = current.store
        if merge_deltas:
            for e, (A, B) in current.deltas.items():
                delta = (B @ A).to(tensor.device)
                if current.transposed:
                    delta = delta.T
                tensor[e] = (tensor[e].float() + delta).to(tensor.dtype)
                merged += 1
        module.__dict__.pop(name)
        module.register_parameter(name, nn.Parameter(tensor, requires_grad=False))
    return merged
