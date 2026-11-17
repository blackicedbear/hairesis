# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export the selected trial as a PEFT LoRA adapter (adapter-only, no base weights).

Every low-rank method stores its edit as ΔW = B @ A per writer, which is a
LoRA update with scaling 1. Ranks differ between writers (abliteration 1,
MPOA 3, KCRN up to 16), so all factors are zero-padded to the largest rank
and ``lora_alpha = r`` (scaling = alpha / r = 1). The adapter applies to the
unmodified base model with PEFT, vLLM, etc.

Not exportable as LoRA: Diode (adds neurons, changes tensor shapes) and
packed MoE experts (3D parameters; standard LoRA targets Linear layers).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from ..modifiers.delta import DeltaLinear, ExpertSlot


def export_lora(model: torch.nn.Module, writers, out_dir: Path, base_model: str, dtype=torch.float32) -> dict:
    """Write adapter_config.json + adapter_model.safetensors from the currently applied deltas."""
    names = {id(m): n for n, m in model.named_modules()}
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    skipped_experts = 0
    for w in writers:
        t = w.target
        if isinstance(t, ExpertSlot):
            skipped_experts += int(t.active)
            continue
        if not isinstance(t, DeltaLinear) or not t.active:
            continue
        name = names[id(t)]  # the wrapper sits where the original Linear was
        factors[name] = (t.A.detach().float().cpu(), t.B.detach().float().cpu())
    if not factors:
        raise RuntimeError("No active low-rank deltas to export (is the trial applied? Diode cannot be a LoRA).")
    r = max(A.shape[0] for A, _ in factors.values())
    tensors = {}
    for name, (A, B) in factors.items():
        rank = A.shape[0]
        Ap = torch.zeros(r, A.shape[1])
        Bp = torch.zeros(B.shape[0], r)
        Ap[:rank], Bp[:, :rank] = A, B
        tensors[f"base_model.model.{name}.lora_A.weight"] = Ap.to(dtype).contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = Bp.to(dtype).contiguous()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": r,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(factors),
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "init_lora_weights": True,
        "inference_mode": True,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return {"modules": len(factors), "rank": r, "skipped_packed_experts": skipped_experts}
