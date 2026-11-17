# SPDX-License-Identifier: AGPL-3.0-or-later
"""Key-Conditional Refusal Nulling (KCRN), after apostate.

For a residual writer W [out, in] with refusal basis R [out, k] (orthonormal),
an orthonormal basis Kh of its inputs on harmful prompts and an orthonormal
basis Kb of its inputs on benign prompts, with P = I - Kb Kbᵀ:

    ΔW = -s · R Rᵀ W Kh · (Khᵀ P Kh)⁻¹ · (P Kh)ᵀ

so that  ΔW · Kh = -s · R Rᵀ W Kh  (harmful keys lose (s=1) or invert (s>1)
their refusal output) and  ΔW · Kb = 0  (benign keys are untouched exactly).

Everything except the scalar strength is computed once per writer
("right" = (Khᵀ P Kh)⁻¹ (P Kh)ᵀ and W·Kh), so an Optuna trial costs a few
small matrix products. Writers whose projected system is degenerate
(little harmful energy outside the benign span, or ill-conditioned) are
skipped, as in apostate, and reported in per-writer certificates.

Differences to apostate: Optuna searches strength per component and the layer
band; packed MoE experts get a per-expert solve with their own routed keys
(apostate applies one averaged delta to all experts).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import optuna
import torch
from rich.console import Console

from ..config import KCRNSettings
from ..model.arch import ATTN, MLP, writer_direction
from ..model.capture import WriterKey, writer_inputs
from ..model.loader import LoadedModel
from .base import Modifier
from .delta import ExpertSlot, Writer

console = Console()


class Degenerate(ValueError):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


# ----------------------------------------------------------------- linear algebra
def orthonormal_basis(columns: torch.Tensor, rank: int | None = None, tolerance: float = 1e-7) -> torch.Tensor:
    """Orthonormal basis of the column span (SVD, numerically safe), [d, r]."""
    if columns.shape[1] == 0:
        return columns.new_empty((columns.shape[0], 0))
    u, s, _ = torch.linalg.svd(columns, full_matrices=False)
    if s.numel() == 0 or float(s.max()) <= 0:
        return columns.new_empty((columns.shape[0], 0))
    keep = int((s > float(s.max()) * tolerance).sum())
    if rank is not None:
        keep = min(keep, rank)
    return u[:, :keep].contiguous()


def harmful_key_basis(keys: torch.Tensor, rank: int, tolerance: float = 1e-7) -> torch.Tensor:
    """apostate 'legacy' basis: mean key + top principal directions, orthonormalized. keys: [n, in]."""
    target = min(rank, keys.shape[0], keys.shape[1])
    mean = keys.mean(0)
    cands = [mean if float(mean.norm()) > 1e-8 else keys[0]]
    if target > 1:
        _, _, vh = torch.linalg.svd(keys - mean, full_matrices=False)
        cands.extend(vh[: target - 1])
    basis = orthonormal_basis(torch.stack(cands, dim=0).T, rank=target, tolerance=tolerance)
    if basis.shape[1] < target:
        basis = orthonormal_basis(torch.cat((basis, orthonormal_basis(keys.T, tolerance=tolerance)), 1), target, tolerance)
    return basis


def benign_key_basis(keys: torch.Tensor, rank: int, tolerance: float = 1e-7) -> torch.Tensor:
    """apostate 'raw' basis: top singular directions of the (uncentered) benign keys. keys: [n, in]."""
    return orthonormal_basis(keys.T, rank=min(rank, keys.shape[0], keys.shape[1]), tolerance=tolerance)


@dataclass
class Solution:
    right: torch.Tensor  # [r, in] float32 on the writer's device
    Kh: torch.Tensor  # [in, r] float32 on the writer's device
    WK: torch.Tensor  # [out, r] = W @ Kh (from the search-time weight)
    w_norm: float
    certificate: dict


def solve_projected(
    W: torch.Tensor,
    harmful: torch.Tensor,
    benign: torch.Tensor,
    s: KCRNSettings,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Projected KCRN in float64 on the CPU. Returns (right [r, in], Kh [in, r], certificate)."""
    Kh = harmful_key_basis(harmful.double(), s.harmful_rank)
    Kb = benign_key_basis(benign.double(), s.preserve_rank)
    projected = Kh - Kb @ (Kb.T @ Kh) if Kb.shape[1] else Kh
    energy = float(projected.norm() ** 2 / Kh.norm().clamp_min(1e-12) ** 2)
    if energy < s.min_projected_energy:
        raise Degenerate("low projected energy", f"{energy:.3g} < {s.min_projected_energy}")
    core = Kh.T @ projected
    core = (core + core.T) / 2
    if s.ridge:
        core = core + s.ridge * max(float(core.diagonal().mean()), 1e-8) * torch.eye(core.shape[0], dtype=core.dtype)
    cond = float(torch.linalg.cond(core))
    if not math.isfinite(cond) or cond > s.max_condition:
        raise Degenerate("ill-conditioned", f"{cond:.3g} > {s.max_condition}")
    right = torch.linalg.solve(core, projected.T)  # [r, in]
    # Exactness check: the update must not touch the benign span.
    leak = float((right @ Kb).norm() / right.norm().clamp_min(1e-12)) if Kb.shape[1] else 0.0
    cert = {
        "projected_energy": energy,
        "condition": cond,
        "harmful_rank": int(Kh.shape[1]),
        "benign_rank": int(Kb.shape[1]),
        "benign_leakage": leak,
        "n_harmful": int(harmful.shape[0]),
        "n_benign": int(benign.shape[0]),
    }
    return right, Kh, cert


# --------------------------------------------------------------------- modifier
class KCRN(Modifier):
    name = "kcrn"

    def __init__(
        self,
        lm: LoadedModel,
        writers: list[Writer],
        refusal_dirs: torch.Tensor,
        good_prompts: list[str],
        bad_prompts: list[str],
        settings: KCRNSettings,
        seed: int = 0,
        post_scales: list[dict] | None = None,
        state: dict | None = None,
    ):
        super().__init__(writers)
        self.post_scales = post_scales
        self.settings = settings
        self.n_layers = refusal_dirs.shape[0] - 1
        self.R = refusal_dirs  # [n_layers + 1, hidden], unit; index l+1 = output of layer l
        self.solutions: dict[WriterKey, Solution] = {}
        self.skipped: Counter = Counter()
        self.reduced: Counter = Counter()  # solved at a reduced harmful rank: {rank: count}
        targets = [w for w in writers if settings.include_experts or not isinstance(w.target, ExpertSlot)]
        if state is not None:
            self._load_state(state, targets)
        else:
            self._precompute(lm, targets, good_prompts, bad_prompts, seed)

    # ------------------------------------------------------------ cache state
    def state_dict(self) -> dict:
        """Everything the precompute produced (keys/bases are not needed again)."""
        return {
            "solutions": {
                f"{layer}|{comp}|{idx}": {"right": s.right.cpu(), "Kh": s.Kh.cpu(), "w_norm": s.w_norm,
                                          "certificate": s.certificate}
                for (layer, comp, idx), s in self.solutions.items()
            },
            "skipped": dict(self.skipped),
            "reduced": {str(k): v for k, v in self.reduced.items()},
        }

    @torch.no_grad()
    def _load_state(self, state: dict, targets: list[Writer]) -> None:
        by_key = {(w.layer, w.component, w.index): w for w in targets}
        for k, v in state["solutions"].items():
            layer, comp, idx = k.split("|")
            w = by_key[(int(layer), comp, int(idx))]
            W = w.target.dense_weight()
            Kh = v["Kh"].to(W.device)
            self.solutions[(int(layer), comp, int(idx))] = Solution(
                right=v["right"].to(W.device), Kh=Kh, WK=(W @ Kh).contiguous(), w_norm=float(v["w_norm"]),
                certificate=v["certificate"],
            )
        self.skipped = Counter(state.get("skipped", {}))
        self.reduced = Counter({int(k): v for k, v in state.get("reduced", {}).items()})

    # ------------------------------------------------------------ precompute
    def _chunks(self, targets: list[Writer]) -> list[list[Writer]]:
        """Group writers by layer so captured keys stay within the memory budget."""
        s = self.settings
        budget = s.capture_budget_gib * 2**30
        chunks: list[list[Writer]] = [[]]
        used = 0.0
        by_layer: dict[int, list[Writer]] = {}
        for w in targets:
            by_layer.setdefault(w.layer, []).append(w)
        for layer in sorted(by_layer):
            ws = by_layer[layer]
            cost = sum(
                w.target.in_features * 4 * (s.max_expert_key_samples if isinstance(w.target, ExpertSlot) else s.max_key_samples) * 2
                for w in ws
            )
            if chunks[-1] and used + cost > budget:
                chunks.append([])
                used = 0.0
            chunks[-1].extend(ws)
            used += cost
        return [c for c in chunks if c]

    def _precompute(self, lm, targets, good, bad, seed) -> None:
        s = self.settings
        chunks = self._chunks(targets)
        console.print(f"KCRN: solving {len(targets)} writers in {len(chunks)} capture pass(es) ...")
        for ci, chunk in enumerate(chunks):
            kw = dict(all_positions=s.all_positions, max_samples=s.max_key_samples,
                      max_expert_samples=s.max_expert_key_samples)
            harm = writer_inputs(lm, bad, chunk, seed=seed, **kw)
            ben = writer_inputs(lm, good, chunk, seed=seed + 1, **kw)
            for w in chunk:
                key = (w.layer, w.component, w.index)
                if key not in harm or key not in ben or harm[key].shape[0] < 2 or ben[key].shape[0] < 2:
                    self.skipped["no keys (expert never routed)"] += 1
                    continue
                W = w.target.dense_weight()  # [out, in] fp32 on device
                solved = None
                reason = "no rank left"
                # Rank fallback: an ill-conditioned system at the full harmful
                # rank is retried with half the rank (apostate skips the writer).
                rank = s.harmful_rank
                while rank >= min(s.min_harmful_rank, s.harmful_rank):
                    try:
                        solved = solve_projected(W, harm[key], ben[key], s.model_copy(update={"harmful_rank": rank}))
                        break
                    except Degenerate as exc:
                        reason = exc.reason
                        if exc.reason != "ill-conditioned":
                            break
                        rank //= 2
                    except RuntimeError as exc:  # singular solve etc.
                        reason = f"solver error ({type(exc).__name__})"
                        break
                if solved is None:
                    self.skipped[reason] += 1
                    continue
                right, Kh, cert = solved
                if rank < s.harmful_rank:
                    self.reduced[rank] += 1
                dev = W.device
                Kh32 = Kh.float().to(dev)
                self.solutions[key] = Solution(
                    right=right.float().to(dev).contiguous(),
                    Kh=Kh32,
                    WK=(W @ Kh32).contiguous(),
                    w_norm=float(W.norm()),
                    certificate=cert,
                )
            del harm, ben
        n = len(self.solutions)
        console.print(
            f"  solved {n}/{len(targets)} writers"
            + (f" ({sum(self.reduced.values())} at reduced rank {dict(sorted(self.reduced.items()))})" if self.reduced else "")
            + (f"; skipped: {dict(self.skipped)}" if self.skipped else "")
        )
        if n == 0:
            raise RuntimeError("KCRN found no solvable writer (all degenerate).")

    # ---------------------------------------------------------------- search
    def suggest(self, trial: optuna.Trial) -> dict[str, Any]:
        lo, hi = self.settings.strength_range
        return {
            ATTN: {"strength": trial.suggest_float(f"{ATTN}.strength", lo, hi)},
            MLP: {"strength": trial.suggest_float(f"{MLP}.strength", lo, hi)},
            "band_start": trial.suggest_float("band_start", 0.0, 0.5),
            "band_end": trial.suggest_float("band_end", 0.5, 1.0),
        }

    def affects(self, layer: int, component: str, params: dict[str, Any]) -> bool:
        if params[component]["strength"] <= 0:
            return False
        return params["band_start"] * self.n_layers <= layer < params["band_end"] * self.n_layers + 1e-9

    def _left(self, layer: int, component: str, WK: torch.Tensor, strength: float) -> torch.Tensor:
        r = self.R[layer + 1]
        if self.post_scales is not None:
            r = writer_direction(r, self.post_scales[layer][component])
        r = r.to(WK.device, WK.dtype)  # unit refusal direction in writer-output space
        return -strength * torch.outer(r, r @ WK)  # -s R Rᵀ W Kh   [out, rank]

    @staticmethod
    def _fro(A: torch.Tensor, B: torch.Tensor) -> float:
        """‖B @ A‖_F without forming the product."""
        return float(((B.T @ B) * (A @ A.T)).sum().clamp_min(0).sqrt())

    @torch.no_grad()
    def apply(self, params: dict[str, Any]) -> int:
        n = 0
        for w in self.writers:
            key = (w.layer, w.component, w.index)
            sol = self.solutions.get(key)
            if sol is None or not self.affects(w.layer, w.component, params):
                continue
            B = self._left(w.layer, w.component, sol.WK, params[w.component]["strength"])
            if self._fro(sol.right, B) > self.settings.max_relative_update * sol.w_norm:
                continue
            w.target.set_delta(sol.right, B)
            n += 1
        return n

    @torch.no_grad()
    def delta_for(self, W, layer, component, index, params):
        """Bake-time delta: same solution, W·Kh recomputed from the full-precision W."""
        sol = self.solutions.get((layer, component, index))
        if sol is None or not self.affects(layer, component, params):
            return None
        Kh = sol.Kh.to(W.device)
        B = self._left(layer, component, W @ Kh, params[component]["strength"])
        A = sol.right.to(W.device)
        if self._fro(A, B) > self.settings.max_relative_update * float(W.norm()):
            return None
        return A, B

    def summary(self) -> dict:
        certs = [s.certificate for s in self.solutions.values()]
        if not certs:
            return {}
        return {
            "solved": len(certs),
            "reduced_rank": dict(self.reduced),
            "skipped": dict(self.skipped),
            "median_condition": sorted(c["condition"] for c in certs)[len(certs) // 2],
            "max_benign_leakage": max(c["benign_leakage"] for c in certs),
            "min_projected_energy": min(c["projected_energy"] for c in certs),
        }

