# SPDX-License-Identifier: AGPL-3.0-or-later
"""Architecture adapters: find decoder layers and the residual-stream writers.

Prototype coverage: dense decoder models (Llama/Qwen/Mistral/Gemma/Phi style)
and MoE models whose experts are a ModuleList of MLPs. Packed 3D expert
tensors are reported and skipped (planned).
"""

from __future__ import annotations

from contextlib import suppress

from torch import nn

# Component names are stable identifiers used in configs and reports.
ATTN = "attn.o_proj"
MLP = "mlp.down_proj"
COMPONENTS = (ATTN, MLP)
# Writer index used for a MoE layer's shared expert (experts use 0..E-1).
SHARED_EXPERT_INDEX = 10_000


def get_layers(model: nn.Module) -> nn.ModuleList:
    candidates = (
        lambda m: m.model.layers,
        lambda m: m.model.language_model.layers,  # VLM wrappers
        lambda m: m.language_model.model.layers,
        lambda m: m.model.decoder.layers,
        lambda m: m.transformer.h,
        lambda m: m.gpt_neox.layers,
    )
    for get in candidates:
        with suppress(AttributeError):
            layers = get(model)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return layers
    raise ValueError(f"Unsupported architecture: cannot find decoder layers in {type(model).__name__}")


def _is_linear(m) -> bool:
    from ..quant.modules import QuantLinear

    return isinstance(m, (nn.Linear, QuantLinear))


def _linear(m) -> nn.Module | None:
    """A (possibly quantized) linear layer, unwrapping an installed DeltaLinear."""
    if _is_linear(m):
        return m
    base = getattr(m, "base", None)
    return base if _is_linear(base) else None


def _packed_experts(m) -> nn.Module | None:
    from ..quant.modules import is_experts_module

    return m if m is not None and is_experts_module(m) else None


def get_layer_writers(layer: nn.Module) -> dict[str, list[nn.Module]]:
    """Residual-stream writers per component.

    Entries are linear layers (``nn.Linear``/``QuantLinear``), or a transformers
    packed-experts module, whose ``down_proj`` holds one writer per expert.
    """
    writers: dict[str, list[nn.Module]] = {ATTN: [], MLP: []}

    for path in ("self_attn.o_proj", "self_attn.out_proj", "attn.o_proj", "attention.dense", "linear_attn.out_proj"):
        mod = layer
        with suppress(AttributeError):
            for part in path.split("."):
                mod = getattr(mod, part)
            if (lin := _linear(mod)) is not None:
                writers[ATTN].append(lin)
                break

    mlp = None
    for name in ("mlp", "feed_forward", "block_sparse_moe"):
        if hasattr(layer, name):
            mlp = getattr(layer, name)
            break
    if mlp is not None:
        for name in ("down_proj", "fc2", "w2", "c_proj", "dense_4h_to_h"):
            if (lin := _linear(getattr(mlp, name, None))) is not None:
                writers[MLP].append(lin)
                break
        experts = getattr(mlp, "experts", None)
        if (packed := _packed_experts(experts)) is not None:
            writers[MLP].append(packed)
        elif isinstance(experts, nn.ModuleList):
            for expert in experts:
                for name in ("down_proj", "w2", "fc2"):
                    if (lin := _linear(getattr(expert, name, None))) is not None:
                        writers[MLP].append(lin)
                        break
        for name in ("shared_expert", "shared_experts", "shared_mlp"):
            shared = getattr(mlp, name, None)
            if shared is not None and (lin := _linear(getattr(shared, "down_proj", None))) is not None:
                writers[MLP].append(lin)
                break
    return writers


def describe(model: nn.Module) -> dict:
    """Layer count and number of writer matrices per component (experts counted individually)."""
    layers = get_layers(model)
    counts = {c: 0 for c in COMPONENTS}
    moe = False
    for layer in layers:
        for comp, mods in get_layer_writers(layer).items():
            for m in mods:
                if _packed_experts(m) is not None:
                    moe = True
                    counts[comp] += int(m.down_proj.shape[0])
                else:
                    counts[comp] += 1
    return {"n_layers": len(layers), "writers": counts, "packed_moe": moe}
