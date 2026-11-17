"""Preflight (offline, local model directories) and the artifact cache."""

import json

import pytest
import torch
from conftest import BAD, GOOD, make_tiny_moe, tiny_lm

from hairesis import preflight as pf
from hairesis.cache import ArtifactCache
from hairesis.config import DiodeSettings, KCRNSettings
from hairesis.directions.mean_diff import refusal_directions
from hairesis.modifiers import delta
from hairesis.modifiers.diode import Diode
from hairesis.modifiers.kcrn import KCRN

GiB = 2**30


def _checks(facts, method="abliteration", quant="none", budget=64 * GiB, tmp="."):
    checks, est = pf.run_checks(facts, method, quant, budget, 1, tmp, tmp, False)
    return {c.name: c for c in checks}, est


# ------------------------------------------------------------------ preflight
def test_preflight_local_dense(tiny_llama_dir, tmp_path):
    facts = pf.gather(str(tiny_llama_dir))
    assert facts.local and facts.files and facts.tensors
    c, est = _checks(facts, tmp=str(tmp_path))
    assert c["format"].status == "ok" and c["architecture"].status == "ok" and c["gpu memory"].status == "ok"
    assert est["need"]["none"] > est["need"]["int8"] > est["need"]["nf4"]
    assert not facts.has_chat_template and c["chat template"].status == "warn"


def test_preflight_memory_counts_quantizable_weights_only(tiny_moe_dir):
    facts = pf.gather(str(tiny_moe_dir))
    full = pf.weight_bytes(facts, "none")
    nf4 = pf.weight_bytes(facts, "nf4")
    embed = sum(t.nbytes for n, t in facts.tensors.items() if "embed" in n or "lm_head" in n or "norm" in n)
    assert embed < nf4 < full  # embeddings/norms stay bf16, experts and linears shrink
    assert pf.expert_count(facts) == 8


def test_preflight_recommends_quantization_when_too_big(tiny_moe_dir, tmp_path):
    facts = pf.gather(str(tiny_moe_dir))
    need = {q: pf.weight_bytes(facts, q) + sum(pf.runtime_bytes(facts, "abliteration").values()) for q in ("none", "nf4")}
    budget = (need["none"] + need["nf4"]) // 2
    c, est = _checks(facts, budget=budget, tmp=str(tmp_path))
    assert c["gpu memory"].status == "fail" and "--model.quantization" in c["gpu memory"].detail
    assert est["recommended"] in ("int8", "nf4")


def test_preflight_blocks_prequantized_and_fused(tiny_llama_dir, tmp_path):
    cfg_path = tiny_llama_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["quantization_config"] = {"quant_method": "fp8"}
    cfg_path.write_text(json.dumps(cfg))
    c, _ = _checks(pf.gather(str(tiny_llama_dir)), tmp=str(tmp_path))
    assert c["format"].status == "fail" and "fp8" in c["format"].detail

    facts = pf.gather(str(tiny_llama_dir))
    facts.config.pop("quantization_config")
    facts.tensors["model.layers.0.mlp.gate_up_proj.weight"] = pf.Tensor("BF16", (256, 64))
    c, _ = _checks(facts, method="diode", tmp=str(tmp_path))
    assert c["method"].status == "fail" and "gate_up_proj" in c["method"].detail


def test_preflight_no_safetensors(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (tmp_path / "pytorch_model.bin").write_bytes(b"x")
    c, _ = _checks(pf.gather(str(tmp_path)), tmp=str(tmp_path))
    assert c["format"].status == "fail" and "pytorch_model.bin" in c["format"].detail


# ---------------------------------------------------------------------- cache
def test_cache_hit_miss_and_key_change(tmp_path):
    calls = []
    cache = ArtifactCache(tmp_path, {"model": "m/x", "dtype": "bf16"})

    def compute():
        calls.append(1)
        return {"t": torch.arange(3), "n": 5}

    a = cache.get_or_compute("means", {"data": 1}, compute)
    b = cache.get_or_compute("means", {"data": 1}, compute)
    assert len(calls) == 1 and torch.equal(a["t"], b["t"]) and cache.hits == ["means"]
    cache.get_or_compute("means", {"data": 2}, compute)  # different input -> recompute
    assert len(calls) == 2
    other = ArtifactCache(tmp_path, {"model": "m/x", "dtype": "fp32"})  # different base key
    other.get_or_compute("means", {"data": 1}, compute)
    assert len(calls) == 3


def test_cache_recovers_from_corrupt_file(tmp_path):
    cache = ArtifactCache(tmp_path, {"model": "m"})
    cache.get_or_compute("x", {}, lambda: 1)
    cache.path("x", {}).write_bytes(b"garbage")
    assert cache.get_or_compute("x", {}, lambda: 2) == 2


def test_cache_disabled(tmp_path):
    cache = ArtifactCache(tmp_path, {"model": "m"}, enabled=False)
    calls = []
    cache.get_or_compute("x", {}, lambda: calls.append(1))
    cache.get_or_compute("x", {}, lambda: calls.append(1))
    assert len(calls) == 2 and not any(tmp_path.iterdir())


def _ids():
    torch.manual_seed(1)
    return torch.randint(0, 128, (2, 10))


@pytest.mark.parametrize("method", ["kcrn", "diode"])
def test_method_state_roundtrip_through_cache(tmp_path, tiny_moe_dir, method):
    """A method rebuilt from a cached state behaves exactly like the freshly fitted one."""
    from transformers import AutoModelForCausalLM

    lm = tiny_lm(AutoModelForCausalLM.from_pretrained(tiny_moe_dir, dtype=torch.bfloat16, device_map={"": "cpu"}))
    raw = refusal_directions(lm.residual_means(BAD), lm.residual_means(GOOD), projected=False)
    cache = ArtifactCache(tmp_path, {"model": "tiny"})
    if method == "kcrn":
        writers = delta.install(lm.model)
        s = KCRNSettings(harmful_rank=4, preserve_rank=8, max_key_samples=64, max_expert_key_samples=32)
        make = lambda state=None: KCRN(lm, writers, raw, GOOD, BAD, s, state=state)  # noqa: E731
        params = {"attn.o_proj": {"strength": 2.0}, "mlp.down_proj": {"strength": 2.0}, "band_start": 0.0, "band_end": 1.0}
    else:
        s = DiodeSettings(benign_pca_rank=8)
        make = lambda state=None: Diode(lm, raw, GOOD, BAD, s, state=state)  # noqa: E731
        params = {"strength": 6.0, "fire_rate": 0.1, "band_start": 0.0, "band_end": 1.0}
    fresh = make()
    fresh.apply(params)
    with torch.no_grad():
        ref = lm.model(_ids()).logits.float()
    fresh.reset()
    state = cache.get_or_compute(f"{method}_fit", {}, fresh.state_dict)
    restored = make(state=cache.get_or_compute(f"{method}_fit", {}, lambda: 1 / 0))
    assert cache.hits == [f"{method}_fit"]
    restored.apply(params)
    with torch.no_grad():
        assert torch.allclose(lm.model(_ids()).logits.float(), ref)
    del state
