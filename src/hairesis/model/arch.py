# SPDX-License-Identifier: AGPL-3.0-or-later
"""Architecture adapters: decoder layers, residual-stream writers, post-writer norms.

Covers dense decoders (Llama/Qwen/Mistral/Gemma/Phi style), hybrid models
(e.g. LFM: short-convolution and attention operators), MoE models with packed
(transformers 5) or ModuleList experts, and post-norm ("sandwich") layouts
where a writer's output is RMS-normalized with a learned scale before it
enters the residual stream (Gemma 2/3, OLMo 2, LFM3).
"""

from __future__ import annotations

from contextlib import suppress

import torch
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

    for path in ("self_attn.o_proj", "self_attn.out_proj", "attn.o_proj", "attention.dense", "linear_attn.out_proj",
                 "conv.out_proj", "mamba.out_proj", "mixer.out_proj"):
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


# ---------------------------------------------------------------- post-writer norms
def _norm_scale(norm: nn.Module | None) -> torch.Tensor | None:
    """Elementwise output scale γ of an RMSNorm-like module (None for Identity/absent)."""
    if norm is None or isinstance(norm, nn.Identity):
        return None
    w = getattr(norm, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 1:
        return None
    w = w.detach().float()
    # Gemma-family RMSNorm multiplies by (1 + weight).
    return w + 1.0 if "gemma" in type(norm).__name__.lower() else w


def post_writer_scales(layer: nn.Module) -> dict[str, torch.Tensor | None]:
    """γ of the norm applied to each component's output before the residual add.

    * LFM3 sandwich norm: post_operator_norm / post_ffn_norm
    * Gemma 2/3, OLMo 2: post_attention_layernorm / post_feedforward_layernorm
      (in Llama-style models ``post_attention_layernorm`` is the *pre*-MLP norm,
      so it only counts when a ``post_feedforward_layernorm`` exists too)
    """
    if hasattr(layer, "post_operator_norm") or hasattr(layer, "post_ffn_norm"):
        return {ATTN: _norm_scale(getattr(layer, "post_operator_norm", None)),
                MLP: _norm_scale(getattr(layer, "post_ffn_norm", None))}
    if hasattr(layer, "post_feedforward_layernorm"):
        return {ATTN: _norm_scale(getattr(layer, "post_attention_layernorm", None)),
                MLP: _norm_scale(layer.post_feedforward_layernorm)}
    return {ATTN: None, MLP: None}


def writer_direction(v: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """Direction to remove from a writer's *output* so the residual contribution
    loses its component along the residual-space direction v.

    With a post-norm out = γ ⊙ y / rms(y):  vᵀ out ∝ (γ ⊙ v)ᵀ y, so y must be
    made orthogonal to u = normalize(γ ⊙ v). Without a post-norm u = v.
    """
    if scale is None:
        return v
    u = v * scale.to(v.device, v.dtype)
    return u / u.norm().clamp_min(1e-12)


def actuator_direction(z: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """Writer-output direction whose post-norm image points along residual direction z
    (γ ⊙ d ∝ z  ->  d ∝ z / γ)."""
    if scale is None:
        return z
    d = z / scale.to(z.device, z.dtype).abs().clamp_min(1e-3) * scale.to(z.device, z.dtype).sign()
    return d / d.norm().clamp_min(1e-12)


# ---------------------------------------------------------------- gated MLPs
GATED_NAMES = (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2"))


def gated_mlp(layer: nn.Module) -> tuple[str, nn.Module, tuple[str, str, str]] | None:
    """(attribute name, module, (gate, up, down) names) of a dense SwiGLU-style MLP, or None."""
    for attr in ("mlp", "feed_forward"):
        mlp = getattr(layer, attr, None)
        if mlp is None:
            continue
        mlp = getattr(mlp, "base", mlp)  # unwrap a Diode wrapper
        if hasattr(mlp, "experts"):
            return None
        for names in GATED_NAMES:
            if all(_linear(getattr(mlp, n, None)) is not None for n in names):
                return attr, mlp, names
    return None
