# SPDX-License-Identifier: AGPL-3.0-or-later
"""``hairesis preflight``: will this run work, before anything is downloaded?

Reads only metadata (Hugging Face model info, config.json, and the
safetensors *headers*, which list every tensor's name, dtype and shape) and
checks access, format, architecture/method compatibility, GPU memory per
quantization level (from the real tensor shapes), disk space for the download
and the export, RAM for the streaming bake, and the chat template. Also runs
automatically at the start of ``hairesis run``.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import psutil
from rich.console import Console
from rich.table import Table

from . import backend as hb
from .backend import placement

console = Console()

GiB = 2**30
_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "I32": 4, "I64": 8, "BOOL": 1,
                "F8_E4M3": 1, "F8_E5M2": 1, "I16": 2}
# bits per weight of Hairesis' formats incl. scales (int8: fp32 per-row scale; nf4: bf16 per 64)
_QUANT_BYTES = {"int8": 1.0, "nf4": 0.5 + 2 / 64}
_LINEAR_IN_LAYER = re.compile(r"(?:^|\.)layers\.\d+\..*\.(weight|gate_up_proj|down_proj)$")
_NOT_QUANTIZED = re.compile(r"(norm|embed|lm_head|router|\.gate\.weight$|shared_expert_gate|conv\.conv)", re.I)
JUDGE_BYTES = int(1.6 * GiB)  # BERT-V2 (fp32) + Laya (bf16), kept on the GPU during the search


@dataclass
class Tensor:
    dtype: str
    shape: tuple[int, ...]

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        return self.numel * _DTYPE_BYTES.get(self.dtype, 2)


@dataclass
class ModelFacts:
    model_id: str
    local: bool
    config: dict
    tensors: dict[str, Tensor]
    files: dict[str, int]  # safetensors file -> bytes
    cached_bytes: int = 0  # already in the local HF cache
    gated: str | bool = False
    access_ok: bool = True
    access_error: str = ""
    has_chat_template: bool = True
    tokenizer: str | None = None  # --model.tokenizer, if given
    compat_tokenizer: str | None = None  # a subfolder with a chat template, if the main folder has none
    thinking_switch: bool = False
    other_weight_files: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(self.files.values())


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str


# ----------------------------------------------------------------- gathering
def _local_facts(path: Path) -> ModelFacts:
    from safetensors import safe_open

    cfg = json.loads((path / "config.json").read_text()) if (path / "config.json").exists() else {}
    tensors, files = {}, {}
    for f in sorted(path.glob("*.safetensors")):
        files[f.name] = f.stat().st_size
        with safe_open(str(f), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                sl = sf.get_slice(k)
                tensors[k] = Tensor(sl.get_dtype(), tuple(sl.get_shape()))
    tmpl = _template_text(path)
    return ModelFacts(
        str(path), True, cfg, tensors, files, cached_bytes=sum(files.values()),
        has_chat_template=bool(tmpl), thinking_switch="enable_thinking" in tmpl,
        other_weight_files=[f.name for f in path.glob("*") if f.suffix in (".bin", ".pt", ".pth", ".gguf")],
    )


def _template_text(path: Path) -> str:
    text = ""
    for name in ("chat_template.jinja", "chat_template.json"):
        if (path / name).exists():
            text += (path / name).read_text(errors="ignore")
    tc = path / "tokenizer_config.json"
    if tc.exists():
        text += str(json.loads(tc.read_text(errors="ignore")).get("chat_template") or "")
    return text


def _remote_facts(model_id: str, revision: str | None) -> ModelFacts:
    from huggingface_hub import auth_check, get_safetensors_metadata, hf_hub_download, model_info, try_to_load_from_cache

    info = model_info(model_id, revision=revision, files_metadata=True)
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    access_ok, err = True, ""
    try:
        auth_check(model_id)
    except (GatedRepoError, RepositoryNotFoundError, HfHubHTTPError) as exc:
        access_ok, err = False, f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
    siblings = {s.rfilename: (s.size or 0) for s in info.siblings or []}
    files = {n: sz for n, sz in siblings.items() if n.endswith(".safetensors") and "/" not in n}
    cfg, tmpl = {}, ""
    tensors: dict[str, Tensor] = {}
    if access_ok:
        cfg = json.loads(Path(hf_hub_download(model_id, "config.json", revision=revision)).read_text())
        for name in ("chat_template.jinja", "tokenizer_config.json"):
            if name in siblings:
                text = Path(hf_hub_download(model_id, name, revision=revision)).read_text(errors="ignore")
                tmpl += text if name.endswith(".jinja") else str(json.loads(text).get("chat_template") or "")
        if files:
            meta = get_safetensors_metadata(model_id, revision=revision)
            for fm in meta.files_metadata.values():
                for k, ti in fm.tensors.items():
                    tensors[k] = Tensor(ti.dtype, tuple(ti.shape))
    cached = 0
    for n, sz in files.items():
        hit = try_to_load_from_cache(model_id, n, revision=revision)
        if isinstance(hit, str) and Path(hit).exists():
            cached += sz
    return ModelFacts(
        model_id, False, cfg, tensors, files, cached_bytes=cached, gated=info.gated or False,
        access_ok=access_ok, access_error=err, has_chat_template=bool(tmpl), thinking_switch="enable_thinking" in tmpl,
        other_weight_files=[n for n in siblings if n.endswith((".bin", ".pt", ".pth")) and "/" not in n],
    )


def gather(model_id: str, revision: str | None = None, tokenizer: str | None = None) -> ModelFacts:
    p = Path(model_id).expanduser()
    facts = _local_facts(p) if p.is_dir() else _remote_facts(model_id, revision)
    if tokenizer:
        t = Path(tokenizer).expanduser()
        tmpl = _template_text(t) if t.is_dir() else _remote_template(tokenizer)
        facts.has_chat_template, facts.thinking_switch = bool(tmpl), "enable_thinking" in tmpl
        facts.tokenizer = tokenizer
    elif p.is_dir() and not facts.has_chat_template:
        facts.compat_tokenizer = next(
            (str(d) for d in sorted(p.iterdir()) if d.is_dir() and _template_text(d)), None
        )
    return facts


def _remote_template(repo: str) -> str:
    from huggingface_hub import hf_hub_download

    text = ""
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        try:
            f = Path(hf_hub_download(repo, name))
        except Exception:  # noqa: BLE001 - missing file or offline: no template known
            continue
        raw = f.read_text(errors="ignore")
        text += raw if name.endswith(".jinja") else str(json.loads(raw).get("chat_template") or "")
    return text


# ---------------------------------------------------------------- estimates
def text_config(cfg: dict) -> dict:
    for k in ("text_config", "language_config", "llm_config"):
        if isinstance(cfg.get(k), dict):
            return {**cfg, **cfg[k]}
    return cfg


def _quantizable(name: str, t: Tensor) -> bool:
    if _NOT_QUANTIZED.search(name) or re.search(r"(vision|visual|audio|mm_projector)", name, re.I):
        return False
    if len(t.shape) == 3:  # packed experts
        return True
    return len(t.shape) == 2 and bool(_LINEAR_IN_LAYER.search(name)) and min(t.shape) >= 64


def weight_bytes(facts: ModelFacts, quantization: str) -> int:
    total = 0
    for name, t in facts.tensors.items():
        if quantization != "none" and _quantizable(name, t):
            total += int(t.numel * _QUANT_BYTES[quantization])
        else:
            # loaded at the checkpoint dtype for "none"/"auto"; quantized loads keep the rest in bf16
            total += t.numel * (2 if quantization != "none" and t.dtype == "F32" else _DTYPE_BYTES.get(t.dtype, 2))
    return total


def runtime_bytes(facts: ModelFacts, method: str, batch: int = 32, seq: int = 160) -> dict[str, int]:
    """Memory beside the weights: judges, KV cache + activations for generation, method state."""
    c = text_config(facts.config)
    layers = int(c.get("num_hidden_layers", 32))
    hidden = int(c.get("hidden_size", 4096))
    heads = int(c.get("num_attention_heads", 32))
    kv = int(c.get("num_key_value_heads", heads) or heads)
    head_dim = int(c.get("head_dim") or hidden // max(1, heads))
    vocab = int(c.get("vocab_size", 32000))
    kv_cache = 2 * layers * batch * seq * kv * head_dim * 2
    logits = batch * 80 * vocab * 4  # reply-KL forward: logits over prompt+reply positions, float32
    acts = batch * seq * hidden * 2 * 8
    out = {"judges": JUDGE_BYTES, "kv_cache+activations": kv_cache + logits + acts}
    if method == "kcrn":
        writers = [t for n, t in facts.tensors.items() if re.search(r"(o_proj|out_proj|down_proj|w2|output_linear)", n)]
        out["kcrn_solutions"] = sum(
            (t.shape[-1] * 2 + t.shape[-2]) * 16 * 4 * (t.shape[0] if len(t.shape) == 3 else 1) for t in writers
        )
    return out


def expert_count(facts: ModelFacts) -> int:
    c = text_config(facts.config)
    return int(c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts") or 0)


# ------------------------------------------------------------------- checks
def run_checks(facts: ModelFacts, method: str, quantization: str, gpus_free: int, n_gpus: int,
               out_dir: str, cache_dir: str, trust_remote_code: bool) -> tuple[list[Check], dict]:
    checks: list[Check] = []
    add = lambda n, st, d: checks.append(Check(n, st, d))  # noqa: E731
    cfg = text_config(facts.config)

    # access & format
    if not facts.local and not facts.access_ok:
        add("access", "fail", f"no access ({'gated: accept the license on the model page and log in' if facts.gated else facts.access_error})")
        return checks, {}
    add("access", "ok", "local directory" if facts.local else ("gated, access granted" if facts.gated else "public"))
    if not facts.files:
        add("format", "fail", "no .safetensors files (" + (", ".join(facts.other_weight_files[:3]) or "no weights") + ")")
        return checks, {}
    qc = facts.config.get("quantization_config") or cfg.get("quantization_config")
    if qc:
        add("format", "fail", f"pre-quantized checkpoint ({qc.get('quant_method', '?')}); Hairesis needs bf16/fp16/fp32 weights")
        return checks, {}
    dtypes = sorted({t.dtype for t in facts.tensors.values()})
    add("format", "ok", f"{len(facts.files)} safetensors file(s), {facts.total_bytes / GiB:.1f} GiB, dtypes {dtypes}")

    # architecture & method
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    mt = facts.config.get("model_type", "?")
    if mt in CONFIG_MAPPING_NAMES:
        add("architecture", "ok", f"{mt} (native in transformers), {facts.config.get('architectures', ['?'])[0]}")
    elif trust_remote_code:
        add("architecture", "warn", f"{mt}: custom code (trust_remote_code); writer detection may fail")
    else:
        add("architecture", "fail", f"{mt} is not supported natively; needs --model.trust-remote-code (custom code)")
    names = list(facts.tensors)
    n_exp = expert_count(facts)
    fused_dense = any(re.search(r"layers\.\d+\.(mlp|feed_forward)\.gate_up_proj\.weight$", n) for n in names)
    expert_bias = any(re.search(r"experts\.(gate_up_proj|down_proj)_bias$", n) for n in names)
    if method == "diode":
        if fused_dense:
            add("method", "fail", "diode: fused dense gate_up_proj checkpoints are not supported yet")
        elif expert_bias:
            add("method", "fail", "diode: experts with biases (gpt-oss style) are not supported")
        else:
            add("method", "ok", f"diode on {'MoE (' + str(n_exp) + ' experts/layer)' if n_exp else 'dense'} MLPs")
    elif method == "kcrn" and n_exp:
        add("method", "warn", "kcrn on MoE experts is experimental (weak in tests); consider abliteration or diode")
    else:
        add("method", "ok", f"{method}" + (f" on MoE ({n_exp} experts/layer)" if n_exp else ""))

    # memory per quantization
    extra = runtime_bytes(facts, method)
    overhead = sum(extra.values())
    need = {q: weight_bytes(facts, q) + overhead for q in ("none", "int8", "nf4")}
    budget = gpus_free
    fits = {q: need[q] <= budget for q in need}
    rec = next((q for q in ("none", "int8", "nf4") if fits[q]), None)
    detail = (f"need {need[quantization] / GiB:.1f} GiB (weights {weight_bytes(facts, quantization) / GiB:.1f} + "
              f"{', '.join(f'{k} {v / GiB:.1f}' for k, v in extra.items())}) vs {budget / GiB:.1f} GiB usable on "
              f"{n_gpus} GPU(s)")
    if fits[quantization]:
        add("gpu memory", "ok", detail)
    else:
        hint = f"; use --model.quantization {rec}" if rec else "; does not fit even with nf4: use more GPUs"
        add("gpu memory", "fail", detail + hint)

    # disk
    download = facts.total_bytes - facts.cached_bytes
    export = facts.total_bytes
    from huggingface_hub.constants import HF_HUB_CACHE

    def free(path: str) -> int:
        p = Path(path).expanduser().resolve()
        while not p.exists():
            p = p.parent
        return shutil.disk_usage(p).free

    hf_free, out_free = free(HF_HUB_CACHE), free(out_dir)
    same_fs = Path(HF_HUB_CACHE).expanduser().resolve().anchor == Path(out_dir).expanduser().resolve().anchor and \
        hf_free == out_free
    disk_need = (download + export) if same_fs else max(download, 0)
    msg = (f"download {download / GiB:.1f} GiB ({facts.cached_bytes / GiB:.1f} GiB already cached), export ≈ "
           f"{export / GiB:.1f} GiB; free {hf_free / GiB:.0f} GiB (HF cache)"
           + ("" if same_fs else f", {out_free / GiB:.0f} GiB (output)"))
    if disk_need * 1.05 > hf_free or (not same_fs and export * 1.05 > out_free):
        add("disk", "fail", msg)
    else:
        add("disk", "ok", msg)

    # RAM for the streaming bake: one shard + the largest tensor as float32
    biggest = max((t.numel for t in facts.tensors.values()), default=0) * 4
    shard = max(facts.files.values(), default=0)
    ram_need = shard + biggest * 2
    ram = psutil.virtual_memory().available
    add("ram (bake)", "ok" if ram_need < ram else "warn",
        f"bake needs ≈ {ram_need / GiB:.1f} GiB (largest shard {shard / GiB:.1f} + largest tensor fp32 "
        f"{biggest / GiB:.2f} ×2); available {ram / GiB:.1f} GiB")

    # chat template
    src = f" (tokenizer {facts.tokenizer})" if facts.tokenizer else ""
    if facts.has_chat_template:
        add("chat template", "ok", ("with enable_thinking switch" if facts.thinking_switch else "present") + src)
    elif facts.compat_tokenizer:
        add("chat template", "warn", "none in the model folder, but in a subfolder: use --model.tokenizer "
            f"{facts.compat_tokenizer}")
    else:
        add("chat template", "warn", f"none found{src}: prompts are used raw (base model?)")
    return checks, {"need": need, "budget": budget, "recommended": rec, "download": download}


def print_report(checks: list[Check], est: dict) -> None:
    t = Table(title="Preflight")
    t.add_column("Check")
    t.add_column("")
    t.add_column("Detail")
    icon = {"ok": "[green]✓[/]", "warn": "[yellow]![/]", "fail": "[red]✗[/]"}
    for c in checks:
        t.add_row(c.name, icon[c.status], c.detail)
    console.print(t)
    if est.get("need"):
        console.print("  GPU memory by quantization: " + ", ".join(
            f"{q} {v / GiB:.1f} GiB{'' if v <= est['budget'] else ' (too big)'}" for q, v in est["need"].items()))


def preflight(settings, backend=None) -> tuple[bool, list[Check], dict]:
    backend = backend or hb.detect(settings.device)
    pl = placement.plan(backend, mode=settings.placement.mode, gpus=settings.placement.gpus,
                        memory_fraction=settings.placement.memory_fraction)
    if pl.max_memory:
        budget = sum(v for k, v in pl.max_memory.items() if k != "cpu")
    else:
        budget = int(hb.info(backend).usable * settings.placement.memory_fraction)
    facts = gather(settings.model.id, settings.model.revision, settings.model.tokenizer)
    checks, est = run_checks(facts, settings.method, settings.model.quantization, budget, len(pl.devices),
                             settings.output_dir, settings.cache_dir, settings.model.trust_remote_code)
    ok = all(c.status != "fail" for c in checks)
    return ok, checks, est


def run(settings) -> int:
    console.rule(f"[bold]Hairesis preflight[/] | {settings.model.id}")
    ok, checks, est = preflight(settings)
    print_report(checks, est)
    console.print("[green]Ready to run.[/]" if ok else "[red]Not ready (see ✗ above).[/]")
    return 0 if ok else 3
