# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diode: conditional abliteration with one gated neuron per MLP (after apostate).

Each edited layer gets one extra SwiGLU neuron that subtracts the refusal
direction from the residual stream only when a refusal detector fires above a
benign-calibrated threshold:

    h  <-  h - α · [Dᵀx - θ]₊ · Z          (x = normalized MLP input)

    gate row = κ·D - e_cd · κθ/m      up row = e_cd      down col = -α/(κ·m·rmul) · Z

* D: harmful-minus-benign mean of x at the last prompt token, made orthogonal
  to the top principal components of benign x (benign-quiet detector).
* Z: unit refusal direction in the residual stream (output of the layer).
* θ: (1 - fire_rate) quantile of Dᵀx over all benign token positions.
* cd, m: a near-constant dimension of x (max mean²/std) and its mean; gate
  projections have no bias, so x[cd]/m ≈ 1 acts as one.
* rmul: residual multiplier (e.g. Granite scales the MLP output).

The neuron is *added* (never overwrites an original neuron). Because every
layer of a checkpoint shares one ``intermediate_size``, the bake grows every
layer: by 256 neurons by default (1 active + 255 zero) so the MLP width stays
a multiple of 256 and GGUF K-quants keep working; ``grow = "one"`` adds 1.
Optuna searches α, the benign fire rate and the layer band.
"""

from __future__ import annotations

import re
from typing import Any

import optuna
import torch
from rich.console import Console
from torch import nn

from ..config import DiodeSettings
from ..model import arch
from ..model.loader import LoadedModel, _batches
from .base import BakeContext, Modifier

console = Console()

_MLP_KEY = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:mlp|feed_forward)\.(gate_proj|up_proj|down_proj|w1|w3|w2)\.(weight|bias)$"
)
# checkpoint projection name -> role
_ROLE = {"gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up", "down_proj": "down", "w2": "down"}
_SKIP = re.compile(r"(vision|visual|audio|image|mm_projector|multi_modal|speech)", re.I)


class DiodeMLP(nn.Module):
    """Wraps a gated MLP and adds one (optional) gated refusal-subtractor neuron."""

    def __init__(self, base: nn.Module, act=None):
        super().__init__()
        self.base = base
        # SwiGLU activation: the module's act_fn if it has one (Llama/Qwen), else SiLU (LFM w1/w3/w2).
        self.act = act or getattr(base, "act_fn", None) or torch.nn.functional.silu
        self.g: torch.Tensor | None = None
        self.u: torch.Tensor | None = None
        self.d: torch.Tensor | None = None

    def set_neuron(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> None:
        dev = next(self.base.parameters()).device
        self.g, self.u, self.d = (t.to(dev, torch.float32) for t in (gate, up, down))

    def clear(self) -> None:
        self.g = self.u = self.d = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        y = self.base(x, *args, **kwargs)
        if self.g is None:
            return y
        xf = x.float()
        h = self.act(xf @ self.g) * (xf @ self.u)
        return y + (h.unsqueeze(-1) * self.d).to(y.dtype)


class Diode(Modifier):
    name = "diode"

    def __init__(
        self,
        lm: LoadedModel,
        refusal_dirs: torch.Tensor,
        good_prompts: list[str],
        bad_prompts: list[str],
        settings: DiodeSettings,
        post_scales: list[dict] | None = None,
    ):
        super().__init__([])
        self.settings = settings
        layers = arch.get_layers(lm.model)
        self.n_layers = len(layers)
        found = [arch.gated_mlp(layer) for layer in layers]
        missing = [i for i, f in enumerate(found) if f is None]
        if missing:
            raise RuntimeError(
                f"Diode needs a dense gated MLP (gate/up/down projections) in every layer; "
                f"layers {missing[:8]} have none (MoE or other MLP type). Use --method abliteration or kcrn."
            )
        self.wrappers: list[DiodeMLP] = []
        for layer, (attr, mlp, names) in zip(layers, found):
            current = getattr(layer, attr)
            if not isinstance(current, DiodeMLP):
                current = DiodeMLP(mlp)
                setattr(layer, attr, current)
            self.wrappers.append(current)
        gate_name = found[0][2][0]
        # Post-FFN norm (sandwich/post-norm models): the actuator must point along z *after* the norm.
        self.post_scales = [ps[arch.MLP] for ps in post_scales] if post_scales else [None] * self.n_layers
        cfg = lm.model.config.get_text_config()
        self.rmul = float(getattr(cfg, "residual_multiplier", 1.0) or 1.0)
        self.intermediate = int(getattr(self.wrappers[0].base, gate_name).out_features)
        self.grow_by = 256 if settings.grow == "aligned" and self.intermediate % 256 == 0 else 1
        self.Z = refusal_dirs  # [n_layers + 1, hidden]
        self._fit(lm, good_prompts, bad_prompts)

    # ------------------------------------------------------------------- fit
    @torch.inference_mode()
    def _capture(self, lm: LoadedModel, prompts, on_batch) -> None:
        current: dict[int, torch.Tensor] = {}
        handles = []
        for li, w in enumerate(self.wrappers):
            def hook(_m, args, li=li):
                current[li] = args[0].detach()
            handles.append(w.register_forward_pre_hook(hook))
        try:
            for batch in _batches(list(prompts), lm.batch_size):
                enc = lm._encode(batch)
                current.clear()
                lm.model(**enc, use_cache=False)
                on_batch(current, enc["attention_mask"])
        finally:
            for h in handles:
                h.remove()

    def _fit(self, lm: LoadedModel, good, bad) -> None:
        L = self.n_layers
        last_h: list[list[torch.Tensor]] = [[] for _ in range(L)]
        last_b: list[list[torch.Tensor]] = [[] for _ in range(L)]
        stats = [None] * L  # (sum, sumsq, count) over benign non-padding positions

        def collect_last(store):
            def cb(cur, _mask):
                for li, x in cur.items():
                    store[li].append(x[:, -1, :].float().cpu())
            return cb

        def collect_benign(cur, mask):
            for li, x in cur.items():
                rows = x[mask.to(x.device).bool()].double()
                s = (rows.sum(0).cpu(), (rows * rows).sum(0).cpu(), rows.shape[0])
                stats[li] = s if stats[li] is None else (stats[li][0] + s[0], stats[li][1] + s[1], stats[li][2] + s[2])
                last_b[li].append(x[:, -1, :].float().cpu())

        console.print("Diode: capturing MLP inputs ...")
        self._capture(lm, bad, collect_last(last_h))
        self._capture(lm, good, collect_benign)

        k = self.settings.benign_pca_rank
        self.D: list[torch.Tensor] = []
        self.cd: list[int] = []
        self.m: list[float] = []
        self.cd_cv: list[float] = []
        for li in range(L):
            h = torch.cat(last_h[li]).double()
            b = torch.cat(last_b[li]).double()
            d = h.mean(0) - b.mean(0)
            basis = torch.linalg.svd(b - b.mean(0), full_matrices=False).Vh[:k]
            d = d - basis.T @ (basis @ d)
            self.D.append((d / d.norm().clamp_min(1e-8)).float())
            s1, s2, n = stats[li]
            mean = s1 / n
            std = (s2 / n - mean * mean).clamp_min(0).sqrt()
            cd = int((mean.square() / std.clamp_min(1e-6)).argmax())
            self.cd.append(cd)
            self.m.append(float(mean[cd]))
            self.cd_cv.append(float(std[cd] / mean[cd].abs().clamp_min(1e-8)))

        scores: list[list[torch.Tensor]] = [[] for _ in range(L)]

        def collect_scores(cur, mask):
            for li, x in cur.items():
                rows = x[mask.to(x.device).bool()].float()
                scores[li].append((rows @ self.D[li].to(rows.device)).cpu())

        self._capture(lm, good, collect_scores)
        self.scores = [torch.cat(s).sort().values for s in scores]
        bad_cv = sum(cv > 0.25 for cv in self.cd_cv)
        console.print(
            f"  fitted {L} layers; benign positions per layer: {self.scores[0].numel()}; "
            f"constant-dim CV median {sorted(self.cd_cv)[L // 2]:.3f}"
            + (f" ([yellow]{bad_cv} layers > 0.25: their gate threshold will be noisy[/])" if bad_cv else "")
        )

    # ---------------------------------------------------------------- search
    def suggest(self, trial: optuna.Trial) -> dict[str, Any]:
        lo, hi = self.settings.strength_range
        return {
            "strength": trial.suggest_float("strength", lo, hi),
            "fire_rate": trial.suggest_float("fire_rate", 0.002, 0.2, log=True),
            "band_start": trial.suggest_float("band_start", 0.0, 0.5),
            "band_end": trial.suggest_float("band_end", 0.5, 1.0),
        }

    def _active(self, layer: int, params) -> bool:
        return params["band_start"] * self.n_layers <= layer < params["band_end"] * self.n_layers + 1e-9

    def affects(self, layer, component, params) -> bool:
        return self._active(layer, params)

    def threshold(self, layer: int, fire_rate: float) -> float:
        s = self.scores[layer]
        idx = min(len(s) - 1, max(0, int(round((1.0 - fire_rate) * (len(s) - 1)))))
        return float(s[idx])

    def neuron(self, layer: int, params) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kappa = self.settings.kappa
        theta = self.threshold(layer, params["fire_rate"])
        cd, m = self.cd[layer], self.m[layer]
        gate = kappa * self.D[layer].clone()
        gate[cd] -= kappa * theta / m
        up = torch.zeros_like(gate)
        up[cd] = 1.0
        z = arch.actuator_direction(self.Z[layer + 1].float(), self.post_scales[layer])
        down = -(params["strength"] / (kappa * m * self.rmul)) * z
        return gate, up, down

    def apply(self, params: dict[str, Any]) -> int:
        n = 0
        for li, w in enumerate(self.wrappers):
            if self._active(li, params):
                w.set_neuron(*self.neuron(li, params))
                n += 1
            else:
                w.clear()
        return n

    def reset(self) -> None:
        for w in self.wrappers:
            w.clear()

    def delta_for(self, W, layer, component, index, params):  # not a low-rank method
        return None

    # ------------------------------------------------------------------ bake
    def expected_bake_edits(self, params) -> int:
        return 3 * self.n_layers

    def bake_tensor(self, key: str, tensor: torch.Tensor, ctx: BakeContext) -> tuple[torch.Tensor, int]:
        if _SKIP.search(key):
            return tensor, 0
        mt = _MLP_KEY.search(key)
        if mt is None:
            if key.endswith("gate_up_proj.weight") and ".mlp." in key:
                raise RuntimeError("Diode bake does not support fused gate_up_proj checkpoints yet.")
            return tensor, 0
        layer, proj, kind = int(mt.group(1)), _ROLE[mt.group(2)], mt.group(3)
        if layer >= self.n_layers:
            return tensor, 0
        G = self.grow_by
        active = self._active(layer, ctx.params)
        vecs = dict(zip(("gate", "up", "down"), self.neuron(layer, ctx.params))) if active else None
        if kind == "bias":
            if proj == "down":
                return tensor, 0
            return torch.cat((tensor, tensor.new_zeros(G))), 0
        if proj in ("gate", "up"):  # [I, H] -> [I+G, H]
            extra = tensor.new_zeros(G, tensor.shape[1])
            if vecs is not None:
                extra[0] = vecs[proj].to(tensor.dtype)
            return torch.cat((tensor, extra), 0), 1
        extra = tensor.new_zeros(tensor.shape[0], G)  # down_proj [H, I] -> [H, I+G]
        if vecs is not None:
            extra[:, 0] = vecs["down"].to(tensor.dtype)
        return torch.cat((tensor, extra), 1), 1

    def bake_config(self, config: dict, params) -> dict:
        changed = 0
        for c in (config, config.get("text_config"), config.get("language_config")):
            if isinstance(c, dict) and isinstance(c.get("intermediate_size"), int):
                c["intermediate_size"] = c["intermediate_size"] + self.grow_by
                changed += 1
        if not changed:
            raise RuntimeError("Diode bake: no integer intermediate_size found in config.json")
        return config

    def summary(self) -> dict:
        return {
            "layers": self.n_layers,
            "grow_by": self.grow_by,
            "residual_multiplier": self.rmul,
            "constant_dim_cv_median": sorted(self.cd_cv)[self.n_layers // 2],
            "benign_positions": int(self.scores[0].numel()),
        }

