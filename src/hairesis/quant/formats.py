# SPDX-License-Identifier: AGPL-3.0-or-later
"""Vendor-neutral weight-only quantization formats, implemented in pure PyTorch.

Both formats quantize along the last (input) dimension of tensors shaped
``[..., out, in]`` and are dequantized on the fly to the compute dtype, so
activations are never quantized (unlike bitsandbytes' LLM.int8, which also
quantizes activations and computes in fp16).

* ``int8``: symmetric per-output-row absmax. ~8.03 bits/weight, rel. error ~0.4-1%.
* ``nf4``:  4-bit NormalFloat with per-block (64) absmax in bf16, two codes per
            byte. ~4.25 bits/weight, rel. error ~9% (same codebook as QLoRA/bnb).

The same code runs on CUDA, ROCm, XPU, MPS and CPU. Quantization is done in
chunks along the leading dimension(s) to bound temporary memory.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

FORMATS = ("int8", "nf4")

# QLoRA NF4 codebook (Dettmers et al. 2023).
_NF4 = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
]
NF4_BLOCK = 64
_CHUNK_ELEMENTS = 1 << 24  # ~16M elements per quantization chunk


def _nf4_code(device) -> torch.Tensor:
    return torch.tensor(_NF4, dtype=torch.float32, device=device)


@dataclass
class QTensor:
    """A quantized ``[..., out, in]`` weight."""

    fmt: str
    data: torch.Tensor  # int8 [..., out, in] | uint8 [..., out, in_pad // 2]
    scale: torch.Tensor  # f32 [..., out]     | bf16 [..., out, in_pad // 64]
    shape: tuple[int, ...]  # logical (unpadded) shape

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size() + self.scale.numel() * self.scale.element_size()

    def to(self, device) -> QTensor:
        return QTensor(self.fmt, self.data.to(device), self.scale.to(device), self.shape)

    def dequantize(self, index: int | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dequantize everything, or only ``[index]`` along the leading dim (one expert)."""
        data = self.data if index is None else self.data[index]
        scale = self.scale if index is None else self.scale[index]
        shape = self.shape if index is None else self.shape[1:]
        if self.fmt == "int8":
            return (data.float() * scale.float().unsqueeze(-1)).to(dtype)
        # bf16 compute for bf16 outputs: absmax is stored in bf16 and the
        # codebook values are exact enough; fp32 when fp32 is requested.
        work = dtype if dtype in (torch.bfloat16, torch.float32) else torch.float32
        return _nf4_dequant(data, scale, shape[-1], work).to(dtype)


# --------------------------------------------------------------------- int8
def _int8_quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = w.float()
    scale = (w.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
    q = torch.round(w / scale.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
    return q, scale


# ---------------------------------------------------------------------- nf4
def _nf4_quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    *lead, n_in = w.shape
    pad = (-n_in) % NF4_BLOCK
    w = w.float()
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    blocks = w.reshape(*lead, -1, NF4_BLOCK)
    absmax = blocks.abs().amax(dim=-1).clamp_min(1e-12)
    normed = blocks / absmax.unsqueeze(-1)
    code = _nf4_code(w.device)
    mids = (code[1:] + code[:-1]) / 2
    idx = torch.bucketize(normed, mids).to(torch.uint8).reshape(*lead, -1)
    packed = (idx[..., 0::2] << 4) | idx[..., 1::2]
    return packed, absmax.to(torch.bfloat16)


_BYTE_LUT: dict[tuple, torch.Tensor] = {}


def _byte_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """[256, 2] table decoding one packed byte into its two NF4 values."""
    key = (str(device), dtype)
    lut = _BYTE_LUT.get(key)
    if lut is None:
        code = torch.tensor(_NF4, dtype=torch.float32)
        b = torch.arange(256)
        lut = torch.stack((code[b >> 4], code[b & 0x0F]), dim=-1).to(device=device, dtype=dtype)
        _BYTE_LUT[key] = lut
    return lut


def _nf4_dequant(packed: torch.Tensor, absmax: torch.Tensor, n_in: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # One gather per byte (two weights) via a 256-entry table: ~4x less work
    # than unpacking nibbles into int64 indices.
    vals = _byte_lut(packed.device, dtype)[packed.int()]  # [..., in_pad/2, 2]
    vals = vals.reshape(*packed.shape[:-1], -1, NF4_BLOCK) * absmax.to(dtype).unsqueeze(-1)
    return vals.flatten(-2)[..., :n_in]


# ------------------------------------------------------------------ public
@torch.no_grad()
def quantize(w: torch.Tensor, fmt: str) -> QTensor:
    """Quantize a ``[..., out, in]`` tensor (on its own device)."""
    if fmt not in FORMATS:
        raise ValueError(f"Unknown quantization format {fmt!r}; expected one of {FORMATS}")
    fn = _int8_quant if fmt == "int8" else _nf4_quant
    shape = tuple(w.shape)
    flat = w.reshape(-1, shape[-1])  # [rows, in]
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, shape[-1]))
    datas, scales = [], []
    for i in range(0, flat.shape[0], rows_per_chunk):
        d, s = fn(flat[i : i + rows_per_chunk])
        datas.append(d)
        scales.append(s)
    data = torch.cat(datas).reshape(*shape[:-1], -1)
    scale = torch.cat(scales).reshape(*shape[:-1], *scales[0].shape[1:])
    return QTensor(fmt, data, scale, shape)


def bits_per_weight(fmt: str) -> float:
    return {"int8": 8.0, "nf4": 4.25}[fmt]
