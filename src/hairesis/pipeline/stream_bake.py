# SPDX-License-Identifier: AGPL-3.0-or-later
"""Streaming bake: apply a modifier to the ORIGINAL checkpoint, shard by shard.

The search may run on a quantized model, but the exported model is produced
from the full-precision safetensors: every residual-writer tensor is loaded,
its delta is recomputed from the full-precision weight with the same
parameters (``Modifier.delta_for``), and the shard is written back. All other
tensors and files (config, tokenizer, vision tower, MTP layers, ...) are copied
unchanged. Peak memory is one shard.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from rich.console import Console
from safetensors import safe_open
from safetensors.torch import save_file

from ..model.arch import ATTN, MLP, SHARED_EXPERT_INDEX
from ..modifiers.base import Modifier

console = Console()

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_SKIP = re.compile(r"(vision|visual|audio|image|mm_projector|multi_modal|speech)", re.I)
_ATTN = re.compile(r"\.(self_attn|attn|attention|linear_attn)\.(o_proj|out_proj|dense)\.weight$")
_MLP_DENSE = re.compile(r"\.(mlp|feed_forward)\.(down_proj|fc2|w2|c_proj|dense_4h_to_h)\.weight$")
_SHARED = re.compile(r"\.(shared_experts?|shared_mlp)\.down_proj\.weight$")
_EXPERT = re.compile(r"\.experts\.(\d+)\.(down_proj|w2|fc2)\.weight$")
_PACKED = re.compile(r"\.(experts\.down_proj|output_linear\.weight)$")

_WEIGHT_FILES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".msgpack", ".h5")


@dataclass(frozen=True)
class KeyInfo:
    layer: int
    component: str
    kind: str  # "linear" | "expert" | "packed"
    expert: int = 0


def classify(key: str, n_layers: int) -> KeyInfo | None:
    if _SKIP.search(key):
        return None
    m = _LAYER.search(key)
    if not m:
        return None
    layer = int(m.group(1))
    if layer >= n_layers:  # e.g. MTP layers appended after the decoder stack
        return None
    if _ATTN.search(key):
        return KeyInfo(layer, ATTN, "linear")
    if (e := _EXPERT.search(key)) is not None:
        return KeyInfo(layer, MLP, "expert", int(e.group(1)))
    if _PACKED.search(key):
        return KeyInfo(layer, MLP, "packed")
    if _SHARED.search(key):
        return KeyInfo(layer, MLP, "linear", SHARED_EXPERT_INDEX)
    if _MLP_DENSE.search(key):
        return KeyInfo(layer, MLP, "linear")
    return None


def resolve_source(model_id: str, revision: str | None) -> Path:
    p = Path(model_id)
    if p.is_dir():
        return p
    return Path(snapshot_download(model_id, revision=revision))


def _copy_aux_files(src: Path, dst: Path) -> None:
    for f in src.rglob("*"):
        if f.is_dir() or f.suffix in _WEIGHT_FILES or f.name.startswith("."):
            continue
        rel = f.relative_to(src)
        if rel.parts[0] == "original":  # duplicate raw weights in some repos
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f.resolve(), dst / rel)


@torch.no_grad()
def bake_checkpoint(
    src: Path,
    dst: Path,
    modifier: Modifier,
    params: dict[str, Any],
    n_layers: int,
    hidden_size: int,
    device: torch.device,
) -> Counter:
    """Write the edited checkpoint to ``dst``. Returns counts of edited tensors per kind."""
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {src} (only safetensors checkpoints are supported)")
    dst.mkdir(parents=True, exist_ok=True)
    _copy_aux_files(src, dst)

    stats: Counter = Counter()
    for shard in shards:
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for key in f.keys():
                t = f.get_tensor(key)
                info = classify(key, n_layers)
                if info is not None and modifier.affects(info.layer, info.component, params):
                    t, n = _edit(t, info, modifier, params, hidden_size, device)
                    stats[info.kind] += n
                tensors[key] = t.contiguous()
        save_file(tensors, str(dst / shard.name), metadata=metadata or {"format": "pt"})
        console.print(f"  {shard.name}: done ({sum(stats.values())} matrices edited so far)")
    return stats


def _edit(t, info: KeyInfo, modifier, params, hidden_size, device) -> tuple[torch.Tensor, int]:
    dtype = t.dtype
    W = t.to(device, torch.float32)
    if info.kind in ("linear", "expert"):
        ab = modifier.delta_for(W, info.layer, info.component, info.expert, params)
        if ab is None:
            return t, 0
        A, B = ab
        return (W + B @ A).to(dtype).cpu(), 1
    # Packed experts stored as one 3D tensor: [E, out, in] or transposed [E, in, out].
    if W.dim() != 3:
        return t, 0
    transposed = W.shape[1] != hidden_size and W.shape[2] == hidden_size
    n = 0
    for e in range(W.shape[0]):
        We = W[e].T if transposed else W[e]
        ab = modifier.delta_for(We, info.layer, info.component, e, params)
        if ab is None:
            continue
        A, B = ab
        d = B @ A
        W[e] += d.T if transposed else d
        n += 1
    return W.to(dtype).cpu(), n


def write_report(dst: Path, report: dict) -> None:
    (dst / "hairesis_report.json").write_text(json.dumps(report, indent=2, default=str))
