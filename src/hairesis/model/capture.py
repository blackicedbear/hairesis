# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capture of writer inputs ("keys") and MLP inputs for closed-form methods.

All captured data is moved to the CPU in float32 immediately, so capture
works the same for single- and multi-GPU placements. Bounded memory comes
from seeded reservoir sampling per writer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import torch

from ..modifiers.delta import DeltaLinear, ExpertSlot, Writer
from .loader import LoadedModel, _batches

WriterKey = tuple[int, str, int]  # (layer, component, index)


class Reservoir:
    """Uniform random subset of at most ``capacity`` rows (seeded, order-independent)."""

    def __init__(self, capacity: int, seed: int):
        self.capacity = capacity
        self.gen = torch.Generator().manual_seed(seed)
        self.rows: torch.Tensor | None = None
        self.scores: torch.Tensor | None = None
        self.seen = 0

    def add(self, rows: torch.Tensor) -> None:
        if rows.numel() == 0:
            return
        rows = rows.float().cpu()
        scores = torch.rand(rows.shape[0], generator=self.gen)
        self.seen += rows.shape[0]
        if self.rows is not None:
            rows = torch.cat((self.rows, rows))
            scores = torch.cat((self.scores, scores))
        if rows.shape[0] > self.capacity:
            keep = torch.topk(scores, self.capacity, sorted=False).indices
            rows, scores = rows[keep], scores[keep]
        self.rows, self.scores = rows, scores

    def get(self) -> torch.Tensor | None:
        return self.rows


def _seed_for(key: WriterKey, base: int) -> int:
    layer, comp, index = key
    return (base * 7_919 + layer * 1_009 + (0 if comp.startswith("attn") else 1) * 9_176 + index * 31) % (2**31 - 1)


@torch.inference_mode()
def writer_inputs(
    lm: LoadedModel,
    prompts: Sequence[str],
    writers: Iterable[Writer],
    all_positions: bool = True,
    max_samples: int = 512,
    max_expert_samples: int = 128,
    seed: int = 0,
) -> dict[WriterKey, torch.Tensor]:
    """Inputs of each writer matrix over the prompts, [n, in] float32 on the CPU.

    Dense writers: last prompt token, or all non-padding positions.
    Packed MoE experts: every token routed to the expert (all positions).
    """
    writers = list(writers)
    reservoirs: dict[WriterKey, Reservoir] = {}
    mask_ref: list[torch.Tensor | None] = [None]
    handles = []
    packed_hooks: dict[int, tuple] = {}

    def reservoir(key: WriterKey, expert: bool) -> Reservoir:
        if key not in reservoirs:
            reservoirs[key] = Reservoir(max_expert_samples if expert else max_samples, _seed_for(key, seed))
        return reservoirs[key]

    def dense_hook(key: WriterKey) -> Callable:
        def hook(_module, args):
            x = args[0]
            if x.dim() == 3:
                mask = mask_ref[0]
                if all_positions and mask is not None and mask.shape == x.shape[:2]:
                    rows = x[mask.to(x.device).bool()]
                elif all_positions:
                    rows = x.reshape(-1, x.shape[-1])
                else:
                    rows = x[:, -1, :]
            else:
                rows = x
            reservoir(key, False).add(rows.detach())

        return hook

    for w in writers:
        key = (w.layer, w.component, w.index)
        if isinstance(w.target, DeltaLinear):
            handles.append(w.target.register_forward_pre_hook(dense_hook(key)))
        elif isinstance(w.target, ExpertSlot):
            packed = w.target.packed
            entry = packed_hooks.setdefault(id(packed), (packed, {}))
            entry[1][w.target.expert] = key

    for packed, experts in packed_hooks.values():
        def record(e, rows, _experts=experts):
            key = _experts.get(e)
            if key is not None:
                reservoir(key, True).add(rows)

        packed.recorder = record

    try:
        for batch in _batches(list(prompts), lm.batch_size):
            enc = lm._encode(batch)
            mask_ref[0] = enc.get("attention_mask")
            lm.model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        for packed, _ in packed_hooks.values():
            packed.recorder = None

    return {k: r.get() for k, r in reservoirs.items() if r.get() is not None}
