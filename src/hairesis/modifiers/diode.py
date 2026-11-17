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
layer, by default by gcd(width, 256) neurons (1 active, the rest zero), so the
width keeps its alignment (GGUF K-quants need 256; MoE grouped_mm kernels need
16-byte rows); ``grow = "one"`` adds 1 (8 for MoE experts).
Optuna searches α, the benign fire rate and the layer band.

MoE layers: the same neuron is appended to *every* routed expert of the layer.
Each token passes through its top-k experts, whose router weights sum to 1
when normalized (Qwen-MoE ``norm_topk_prob``, Mixtral/Granite softmax over
top-k) or to a constant (DeepSeek/GLM ``routed_scaling_factor``), so the
neuron contributes once per token whatever the routing (un-normalized
routers only rescale α, which the search tunes). At search time the neuron is
appended inside ``PackedExperts`` on access, so the model's own expert code
computes exactly what the baked checkpoint computes. The bake grows
``moe_intermediate_size`` (or whatever key holds the expert width), and
shared experts whose width is derived from it (DeepSeek/GLM:
moe_intermediate_size * n_shared_experts) with zero neurons.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import optuna
import torch
from rich.console import Console
from torch import nn

from ..config import DiodeSettings
from ..model import arch
from ..model.loader import LoadedModel, _batches
from ..quant.modules import PackedExperts, is_experts_module
from .base import BakeContext, Modifier

console = Console()

_MLP_KEY = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:mlp|feed_forward)\.(gate_proj|up_proj|down_proj|w1|w3|w2)\.(weight|bias)$"
)
_BLOCK = r"(?:mlp|feed_forward|block_sparse_moe)"
_EXPERT_KEY = re.compile(
    rf"(?:^|\.)layers\.(\d+)\.{_BLOCK}\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w3|w2)\.(weight|bias)$"
)
_PACKED_KEY = re.compile(
    rf"(?:^|\.)layers\.(\d+)\.{_BLOCK}\.(experts\.gate_up_proj|experts\.down_proj|input_linear\.weight|output_linear\.weight)$"
)
_SHARED_KEY = re.compile(
    rf"(?:^|\.)layers\.(\d+)\.{_BLOCK}\.shared_experts?\.(gate_proj|up_proj|down_proj|w1|w3|w2)\.(weight|bias)$"
)
_PACKED_ROLE = {"experts.gate_up_proj": "gate_up", "input_linear.weight": "gate_up",
                "experts.down_proj": "down", "output_linear.weight": "down"}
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


@dataclass
class Site:
    """Where a layer's Diode neuron lives."""

    kind: str  # "dense" | "experts" | "none" (layer without MLP, e.g. pure Mamba)
    hook_module: nn.Module | None = None  # its forward input is the normalized MLP input x
    wrapper: DiodeMLP | None = None  # dense
    experts: nn.Module | None = None  # MoE packed experts module
    intermediate: int = 0
    shared_width: int = 0  # shared expert width (MoE), 0 = none
    extra: dict = field(default_factory=dict)

    def set_neuron(self, gate, up, down) -> None:
        if self.kind == "dense":
            self.wrapper.set_neuron(gate, up, down)
        elif self.kind == "experts":
            self.experts.gate_up_proj.neuron = (gate.float(), up.float())
            self.experts.down_proj.neuron = down.float()

    def clear(self) -> None:
        if self.kind == "dense":
            self.wrapper.clear()
        elif self.kind == "experts":
            self.experts.gate_up_proj.neuron = None
            self.experts.down_proj.neuron = None


def _moe_block(layer: nn.Module):
    for attr in ("mlp", "feed_forward", "block_sparse_moe"):
        blk = getattr(layer, attr, None)
        if blk is not None and is_experts_module(getattr(blk, "experts", None)):
            return blk
    return None


def _gated_width(m: nn.Module | None) -> int:
    if m is None:
        return 0
    for names in arch.GATED_NAMES:
        lin = arch._linear(getattr(m, names[0], None))
        if lin is not None:
            return int(lin.out_features)
    return 0


def _resolve_key(cfg: dict, width: int, candidates: tuple[str, ...]) -> str:
    for k in candidates:
        if cfg.get(k) == width:
            return k
    raise RuntimeError(f"Diode bake: no config key in {candidates} equals the MLP width {width}")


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
        state: dict | None = None,
    ):
        super().__init__([])
        from ..quant.hf import prepare_unquantized

        self.settings = settings
        prepare_unquantized(lm.model)  # packed experts -> PackedExperts (no-op if quantized/dense)
        layers = arch.get_layers(lm.model)
        self.n_layers = len(layers)
        self.sites: list[Site] = []
        bad_layers = []
        for li, layer in enumerate(layers):
            dense = arch.gated_mlp(layer)
            blk = _moe_block(layer) if dense is None else None
            if dense is not None:
                attr, mlp, names = dense
                current = getattr(layer, attr)
                if not isinstance(current, DiodeMLP):
                    current = DiodeMLP(mlp)
                    setattr(layer, attr, current)
                width = int(arch._linear(getattr(mlp, names[0])).out_features)
                self.sites.append(Site("dense", current, wrapper=current, intermediate=width))
            elif blk is not None:
                ex = blk.experts
                if not getattr(ex, "has_gate", True) or getattr(ex, "has_bias", False):
                    bad_layers.append(li)
                    self.sites.append(Site("none"))
                    continue
                gu: PackedExperts = ex.gate_up_proj
                width = (gu.shape[2] if gu.transposed else gu.shape[1]) // 2
                shared = getattr(blk, "shared_experts", None) or getattr(blk, "shared_expert", None)
                self.sites.append(Site("experts", blk, experts=ex, intermediate=int(width),
                                       shared_width=_gated_width(shared),
                                       extra={"shared_gated": hasattr(blk, "shared_expert_gate")}))
            elif not any(hasattr(layer, a) for a in ("mlp", "feed_forward", "block_sparse_moe")):
                self.sites.append(Site("none"))  # e.g. Mamba-only layer
            else:
                bad_layers.append(li)
                self.sites.append(Site("none"))
        if bad_layers:
            raise RuntimeError(
                f"Diode: unsupported MLP type in layers {bad_layers[:8]} (needs a gated dense MLP or packed gated "
                f"experts without biases). Use --method abliteration or kcrn."
            )
        if not any(s.kind != "none" for s in self.sites):
            raise RuntimeError("Diode: no layer with a supported MLP found.")
        self.active_layers = [i for i, s in enumerate(self.sites) if s.kind != "none"]
        # Post-FFN norm (sandwich/post-norm models): the actuator must point along z *after* the norm.
        self.post_scales = [ps[arch.MLP] for ps in post_scales] if post_scales else [None] * self.n_layers
        cfg = lm.model.config.get_text_config()
        self.rmul = float(getattr(cfg, "residual_multiplier", 1.0) or 1.0)
        self.n_shared = int(getattr(cfg, "n_shared_experts", 0) or 0)
        self._expert_key: str | None = None

        def grow(width: int, min_align: int = 1) -> int:
            # "aligned": keep the alignment the width already has (up to 256), so GGUF
            # K-quants (256) and aligned kernels keep working. MoE experts additionally
            # need 16-byte rows for grouped_mm (8 bf16 elements), so never less than 8.
            g = math.gcd(width, 256) if settings.grow == "aligned" else 1
            if width % min_align == 0:
                g = max(g, min_align)
            return g

        dense_w = {s.intermediate for s in self.sites if s.kind == "dense"}
        expert_w = {s.intermediate for s in self.sites if s.kind == "experts"}
        if len(dense_w) > 1 or len(expert_w) > 1:
            raise RuntimeError("Diode: layers with different MLP widths are not supported yet.")
        self.dense_width = next(iter(dense_w), 0)
        self.expert_width = next(iter(expert_w), 0)
        self.grow_dense = grow(self.dense_width) if self.dense_width else 0
        self.grow_experts = grow(self.expert_width, min_align=8) if self.expert_width else 0
        self.grow_by = self.grow_dense or self.grow_experts  # summary / backwards compatibility
        self.Z = refusal_dirs  # [n_layers + 1, hidden]
        if state is not None:
            for k in ("D", "cd", "m", "cd_cv", "scores"):
                setattr(self, k, state[k])
            self.calibrated_on_responses = state.get("calibrated_on_responses", 0)
        else:
            self._fit(lm, good_prompts, bad_prompts)

    def state_dict(self) -> dict:
        return {"D": self.D, "cd": self.cd, "m": self.m, "cd_cv": self.cd_cv, "scores": self.scores,
                "calibrated_on_responses": getattr(self, "calibrated_on_responses", 0)}

    # ------------------------------------------------------------------- fit
    @torch.inference_mode()
    def _capture(self, lm: LoadedModel, prompts, on_batch, responses=None) -> None:
        """Run the prompts (optionally followed by given responses) and hand the MLP inputs to on_batch."""
        current: dict[int, torch.Tensor] = {}
        handles = []
        for li in self.active_layers:
            def hook(_m, args, kwargs=None, li=li):
                x = args[0] if args else (kwargs or {}).get("hidden_states")
                current[li] = x.detach()
            handles.append(self.sites[li].hook_module.register_forward_pre_hook(hook, with_kwargs=True))
        try:
            for start in range(0, len(prompts), lm.batch_size):
                batch = list(prompts[start : start + lm.batch_size])
                if responses is None:
                    enc = lm._encode(batch)
                else:
                    enc = lm.encode_with_responses(batch, responses[start : start + lm.batch_size])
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
        stats: list = [None] * L  # (sum, sumsq, count) over benign non-padding positions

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

        kinds = {k: sum(s.kind == k for s in self.sites) for k in ("dense", "experts")}
        console.print(f"Diode: capturing MLP inputs ({kinds['dense']} dense, {kinds['experts']} MoE layers) ...")
        self._capture(lm, bad, collect_last(last_h))
        self._capture(lm, good, collect_benign)
        # Benign *answer* tokens: the neuron also sees them during generation, so the
        # threshold and the constant dimension must be calibrated on them too.
        n_resp = min(self.settings.calibration_responses, len(good)) if lm.tokenizer is not None else 0
        resp_prompts, responses = [], None
        if n_resp:
            resp_prompts = list(good[:n_resp])
            responses = lm.generate(resp_prompts, max_new_tokens=self.settings.response_tokens)

            def collect_stats_only(cur, mask):
                for li, x in cur.items():
                    rows = x[mask.to(x.device).bool()].double()
                    s = (rows.sum(0).cpu(), (rows * rows).sum(0).cpu(), rows.shape[0])
                    stats[li] = (stats[li][0] + s[0], stats[li][1] + s[1], stats[li][2] + s[2])

            self._capture(lm, resp_prompts, collect_stats_only, responses=responses)

        k = self.settings.benign_pca_rank
        self.D: list = [None] * L
        self.cd: list = [None] * L
        self.m: list = [None] * L
        self.cd_cv: list[float] = []
        for li in self.active_layers:
            h = torch.cat(last_h[li]).double()
            b = torch.cat(last_b[li]).double()
            d = h.mean(0) - b.mean(0)
            basis = torch.linalg.svd(b - b.mean(0), full_matrices=False).Vh[:k]
            d = d - basis.T @ (basis @ d)
            self.D[li] = (d / d.norm().clamp_min(1e-8)).float()
            s1, s2, n = stats[li]
            mean = s1 / n
            std = (s2 / n - mean * mean).clamp_min(0).sqrt()
            cd = int((mean.square() / std.clamp_min(1e-6)).argmax())
            self.cd[li] = cd
            self.m[li] = float(mean[cd])
            self.cd_cv.append(float(std[cd] / mean[cd].abs().clamp_min(1e-8)))

        scores: list[list[torch.Tensor]] = [[] for _ in range(L)]

        def collect_scores(cur, mask):
            for li, x in cur.items():
                rows = x[mask.to(x.device).bool()].float()
                scores[li].append((rows @ self.D[li].to(rows.device)).cpu())

        self._capture(lm, good, collect_scores)
        if n_resp:
            self._capture(lm, resp_prompts, collect_scores, responses=responses)
        self.scores = [torch.cat(s).sort().values if s else None for s in scores]
        self.calibrated_on_responses = n_resp
        n_act = len(self.active_layers)
        bad_cv = sum(cv > 0.25 for cv in self.cd_cv)
        console.print(
            f"  fitted {n_act} layers; benign positions per layer: {self.scores[self.active_layers[0]].numel()}; "
            f"constant-dim CV median {sorted(self.cd_cv)[n_act // 2]:.3f}"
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
        if self.sites[layer].kind == "none":
            return False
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
        for li, site in enumerate(self.sites):
            if self._active(li, params):
                site.set_neuron(*self.neuron(li, params))
                n += 1
            else:
                site.clear()
        return n

    def reset(self) -> None:
        for site in self.sites:
            site.clear()

    def delta_for(self, W, layer, component, index, params):  # not a low-rank method
        return None

    # ------------------------------------------------------------------ bake
    def expected_bake_edits(self, params) -> int | None:
        if all(s.kind in ("dense", "none") for s in self.sites):
            return 3 * sum(s.kind == "dense" for s in self.sites)
        return None  # depends on the checkpoint's expert layout (per-expert keys or packed)

    def _vecs(self, layer: int, params) -> dict | None:
        if not self._active(layer, params):
            return None
        return dict(zip(("gate", "up", "down"), self.neuron(layer, params)))

    @staticmethod
    def _grow_rows(t: torch.Tensor, G: int, row: torch.Tensor | None) -> torch.Tensor:
        extra = t.new_zeros(G, *t.shape[1:])
        if row is not None:
            extra[0] = row.to(t.dtype)
        return torch.cat((t, extra), 0)

    @staticmethod
    def _grow_cols(t: torch.Tensor, G: int, col: torch.Tensor | None) -> torch.Tensor:
        extra = t.new_zeros(t.shape[0], G)
        if col is not None:
            extra[:, 0] = col.to(t.dtype)
        return torch.cat((t, extra), 1)

    def bake_tensor(self, key: str, tensor: torch.Tensor, ctx: BakeContext) -> tuple[torch.Tensor, int]:
        if _SKIP.search(key):
            return tensor, 0
        for regex, handler in ((_EXPERT_KEY, self._bake_expert), (_PACKED_KEY, self._bake_packed),
                               (_SHARED_KEY, self._bake_shared), (_MLP_KEY, self._bake_dense)):
            mt = regex.search(key)
            if mt is not None:
                layer = int(mt.group(1))
                if layer >= self.n_layers:
                    return tensor, 0
                return handler(mt, layer, tensor, ctx)
        if key.endswith("gate_up_proj.weight") and (".mlp." in key or ".feed_forward." in key):
            raise RuntimeError("Diode bake does not support fused dense gate_up_proj checkpoints yet.")
        return tensor, 0

    def _bake_linear(self, proj: str, kind: str, tensor, G, vecs) -> tuple[torch.Tensor, int]:
        if kind == "bias":
            return (tensor, 0) if proj == "down" else (torch.cat((tensor, tensor.new_zeros(G))), 0)
        if proj in ("gate", "up"):  # [I, H] -> [I+G, H]
            return self._grow_rows(tensor, G, None if vecs is None else vecs[proj]), 1
        return self._grow_cols(tensor, G, None if vecs is None else vecs["down"]), 1  # [H, I] -> [H, I+G]

    def _bake_dense(self, mt, layer, tensor, ctx):
        if self.sites[layer].kind != "dense":
            return tensor, 0
        return self._bake_linear(_ROLE[mt.group(2)], mt.group(3), tensor, self.grow_dense, self._vecs(layer, ctx.params))

    def _bake_expert(self, mt, layer, tensor, ctx):
        if self.sites[layer].kind != "experts":
            return tensor, 0
        return self._bake_linear(_ROLE[mt.group(3)], mt.group(4), tensor, self.grow_experts,
                                 self._vecs(layer, ctx.params))

    def _bake_packed(self, mt, layer, tensor, ctx):
        site = self.sites[layer]
        if site.kind != "experts":
            return tensor, 0
        role, G, vecs = _PACKED_ROLE[mt.group(2)], self.grow_experts, self._vecs(layer, ctx.params)
        H = self.Z.shape[1]
        t = tensor
        transposed = t.shape[-1] != H  # (out, in) layout has the hidden size last for gate_up, ...
        if role == "down":
            transposed = t.shape[1] != H  # ... and first for down
            t = t.transpose(1, 2) if transposed else t  # -> [E, H, I]
            extra = t.new_zeros(t.shape[0], t.shape[1], G)
            if vecs is not None:
                extra[:, :, 0] = vecs["down"].to(t.dtype)
            out = torch.cat((t, extra), 2)
            return (out.transpose(1, 2) if transposed else out).contiguous(), 1
        t = t.transpose(1, 2) if transposed else t  # -> [E, 2I, H]
        I = t.shape[1] // 2
        eg = t.new_zeros(t.shape[0], G, H)
        eu = t.new_zeros(t.shape[0], G, H)
        if vecs is not None:
            eg[:, 0], eu[:, 0] = vecs["gate"].to(t.dtype), vecs["up"].to(t.dtype)
        if site.experts.gate_up_proj.concatenated:
            out = torch.cat((t[:, :I], eg, t[:, I:], eu), 1)
        else:  # interleaved gate/up rows
            out = torch.cat((t, torch.stack((eg, eu), 2).reshape(t.shape[0], 2 * G, H)), 1)
        return (out.transpose(1, 2) if transposed else out).contiguous(), 1

    def _shared_growth(self, layer: int) -> int:
        """Zero neurons a shared expert needs when its width is derived from the grown expert width."""
        site = self.sites[layer]
        if site.kind != "experts" or not self.n_shared or site.shared_width != self.expert_width * self.n_shared:
            return 0
        return self.grow_experts * self.n_shared if self._expert_key == "moe_intermediate_size" else 0

    def _bake_shared(self, mt, layer, tensor, ctx):
        G = self._shared_growth(layer)
        if not G:
            return tensor, 0
        return self._bake_linear(_ROLE[mt.group(2)], mt.group(3), tensor, G, None)

    def bake_config(self, config: dict, params) -> dict:
        targets = [c for c in (config, config.get("text_config"), config.get("language_config")) if isinstance(c, dict)]
        cfg = next((c for c in reversed(targets) if any(isinstance(c.get(k), int) for k in
                    ("intermediate_size", "moe_intermediate_size"))), None)
        if cfg is None:
            raise RuntimeError("Diode bake: no MLP width found in config.json")
        self._expert_key = None
        updates: dict[str, int] = {}
        if self.dense_width:
            key = _resolve_key(cfg, self.dense_width, ("intermediate_size", "ffn_hidden_size", "ffn_dim"))
            updates[key] = self.dense_width + self.grow_dense
        if self.expert_width:
            key = _resolve_key(cfg, self.expert_width,
                               ("moe_intermediate_size", "expert_intermediate_size", "intermediate_size"))
            if key in updates:
                raise RuntimeError("Diode bake: dense and expert widths share one config key.")
            self._expert_key = key
            updates[key] = self.expert_width + self.grow_experts
        for c in targets:
            for k, v in updates.items():
                if isinstance(c.get(k), int):
                    c[k] = v
        return config

    def summary(self) -> dict:
        n_act = len(self.active_layers)
        return {
            "layers": n_act,
            "dense_layers": sum(s.kind == "dense" for s in self.sites),
            "moe_layers": sum(s.kind == "experts" for s in self.sites),
            "grow_dense": self.grow_dense,
            "grow_experts": self.grow_experts,
            "residual_multiplier": self.rmul,
            "constant_dim_cv_median": sorted(self.cd_cv)[n_act // 2],
            "benign_positions": int(self.scores[self.active_layers[0]].numel()),
            "calibrated_on_responses": getattr(self, "calibrated_on_responses", 0),
        }
