# SPDX-License-Identifier: AGPL-3.0-or-later
"""On-the-fly quantization while transformers streams the checkpoint in.

Registers a ``hairesis`` quantization method with transformers. During
``from_pretrained`` every tensor that needs quantization arrives (on its
target device, after transformers merged per-expert tensors into packed 3D
tensors) and is quantized immediately, so peak memory is roughly the quantized
model plus one full-precision tensor. Neither bitsandbytes nor torchao
quantizes packed MoE experts, which is why Hairesis does this itself.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers.core_model_loading import ConversionOps
from transformers.quantizers import HfQuantizer, register_quantization_config, register_quantizer
from transformers.quantizers.quantizers_utils import get_module_from_name
from transformers.utils.quantization_config import QuantizationConfigMixin

from .formats import FORMATS, bits_per_weight, quantize
from .modules import PACKED_PARAMS, PackedExperts, QuantLinear, is_experts_module

METHOD = "hairesis"
MIN_DIM = 64  # tiny projections (routers, shared-expert gates) stay unquantized


@register_quantization_config(METHOD)
class HairesisQuantConfig(QuantizationConfigMixin):
    def __init__(self, fmt: str = "nf4", skip_modules: list[str] | None = None, **kwargs):
        if fmt not in FORMATS:
            raise ValueError(f"fmt must be one of {FORMATS}")
        self.quant_method = METHOD
        self.fmt = fmt
        self.skip_modules = skip_modules or []

    def to_dict(self) -> dict:
        return {"quant_method": METHOD, "fmt": self.fmt, "skip_modules": self.skip_modules}


class _Quantize(ConversionOps):
    def __init__(self, quantizer: HairesisHfQuantizer):
        self.quantizer = quantizer

    def convert(self, input_dict, full_layer_name=None, model=None, **kwargs):
        fmt = self.quantizer.quantization_config.fmt
        out = {}
        for name, value in input_dict.items():
            if isinstance(value, list):
                value = value[0]
            module, pname = get_module_from_name(model, name)
            q = quantize(value, fmt)
            # Only the quantized data goes back through the loader; the scale
            # is attached to the module directly (the loader does not handle
            # extra non-checkpoint keys reliably).
            out[name] = nn.Parameter(q.data, requires_grad=False)
            self.quantizer.scales[(id(module), pname)] = q.scale
            self.quantizer.packed_shapes[(id(module), pname)] = q.shape
            module._is_hf_initialized = True
        return out


@register_quantizer(METHOD)
class HairesisHfQuantizer(HfQuantizer):
    requires_calibration = False

    def __init__(self, quantization_config: HairesisQuantConfig, **kwargs):
        super().__init__(quantization_config, **kwargs)
        self.packed_shapes: dict[tuple[int, str], tuple[int, ...]] = {}
        self.scales: dict[tuple[int, str], torch.Tensor] = {}

    @property
    def quantized_element_size(self) -> float:
        return bits_per_weight(self.quantization_config.fmt) / 8

    def validate_environment(self, *args, **kwargs):
        return

    def _skip(self, name: str) -> bool:
        return any(name == s or name.startswith(s + ".") or name.endswith("." + s) for s in self.skip)

    def _process_model_before_weight_loading(self, model, device_map=None, **kwargs):
        self.skip = self.get_modules_to_not_convert(
            model,
            self.quantization_config.skip_modules,
            getattr(model, "_keep_in_fp32_modules", None),
            add_default_skips=True,  # lm_head / tied output embeddings stay full precision
        )
        fmt = self.quantization_config.fmt
        for name, module in list(model.named_modules()):
            if self._skip(name):
                continue
            for child_name, child in list(module.named_children()):
                full = f"{name}.{child_name}" if name else child_name
                if self._skip(full) or type(child) is not nn.Linear:
                    continue
                if min(child.in_features, child.out_features) < MIN_DIM:
                    continue
                q = QuantLinear(child.in_features, child.out_features, child.bias is not None, fmt, device="meta",
                                dtype=child.weight.dtype)
                setattr(module, child_name, q)

    def param_needs_quantization(self, model, param_name: str, **kwargs) -> bool:
        module, name = get_module_from_name(model, param_name)
        if isinstance(module, QuantLinear):
            return name == "weight"
        return is_experts_module(module) and name in PACKED_PARAMS

    def _process_model_after_weight_loading(self, model, **kwargs):
        from .formats import QTensor

        fmt = self.quantization_config.fmt
        dtype = model.dtype if model.dtype.is_floating_point else torch.bfloat16
        missing = []
        for name, module in model.named_modules():
            if isinstance(module, QuantLinear):
                scale = self.scales.pop((id(module), "weight"), None)
                if scale is None:
                    missing.append(name)
                else:
                    module.weight_scale = scale
                continue
            if not is_experts_module(module):
                continue
            for p in PACKED_PARAMS:
                data = getattr(module, p)
                if isinstance(data, PackedExperts):
                    continue
                scale = self.scales.pop((id(module), p), None)
                shape = self.packed_shapes.get((id(module), p))
                if scale is None or shape is None:
                    missing.append(f"{name}.{p}")
                    continue
                q = QTensor(fmt, data.data, scale, shape)
                del module._parameters[p]
                object.__setattr__(module, p, PackedExperts(q, bool(module.is_transposed), dtype))
        if missing:
            raise RuntimeError(f"Quantization incomplete, no quantized data for: {missing[:5]} ...")
        _set_eager_experts(model)
        model.hairesis_quant_fmt = fmt
        return model

    def get_quantize_ops(self):
        return _Quantize(self)

    def is_serializable(self):
        return False

    @property
    def is_trainable(self) -> bool:
        return False


def _set_eager_experts(model: nn.Module) -> None:
    """Packed-expert wrappers are indexed per expert, which only the eager experts path does."""
    configs = [model.config] + [
        getattr(model.config, n) for n in ("text_config", "language_config") if hasattr(model.config, n)
    ]
    for cfg in configs:
        if cfg is not None and hasattr(cfg, "_experts_implementation"):
            cfg._experts_implementation = "eager"
    for module in model.modules():
        if is_experts_module(module) and hasattr(module, "config"):
            module.config._experts_implementation = "eager"


def prepare_unquantized(model: nn.Module) -> int:
    """Wrap packed experts of a non-quantized model so deltas can be applied. Returns #experts modules."""
    from .modules import wrap_experts

    dtype = model.dtype
    n = 0
    for module in model.modules():
        if is_experts_module(module):
            wrap_experts(module, dtype)
            n += 1
    if n:
        _set_eager_experts(model)
    return n
