"""Quantization formats, quantized loading, packed MoE experts and the streaming bake."""

import copy

import pytest
import torch
from transformers import AutoModelForCausalLM

from hairesis.config import AbliterationSettings
from hairesis.model import arch
from hairesis.modifiers import delta
from hairesis.modifiers.abliteration import Abliteration
from hairesis.pipeline import stream_bake
from hairesis.quant import PackedExperts, QuantLinear, quantize
from hairesis.quant.hf import HairesisQuantConfig


def _ids(vocab=128):
    torch.manual_seed(1)
    return torch.randint(0, vocab, (2, 10))


def _params(n_layers, scope="global"):
    last = n_layers - 1
    comp = {"max_weight": 1.2, "max_weight_position": last / 2, "min_weight": 0.6, "min_weight_distance": last + 1}
    return {"direction_scope": scope, "direction_index": last / 2, arch.ATTN: dict(comp), arch.MLP: dict(comp)}


def _directions(n_layers, hidden, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(n_layers + 1, hidden, generator=g), dim=-1)


def _load(path, quantization="none"):
    kw = {}
    if quantization != "none":
        kw["quantization_config"] = HairesisQuantConfig(fmt=quantization)
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cpu"}, **kw).eval()


# ------------------------------------------------------------------ formats
@pytest.mark.parametrize("fmt,max_err", [("int8", 0.01), ("nf4", 0.11)])
def test_format_roundtrip(fmt, max_err):
    torch.manual_seed(0)
    W = torch.randn(4, 96, 200) * 0.02  # 200 is not a multiple of the NF4 block -> padding
    q = quantize(W, fmt)
    D = q.dequantize()
    assert D.shape == W.shape
    assert ((D - W).norm() / W.norm()) < max_err
    assert torch.equal(q.dequantize(2), D[2])  # per-expert access matches


# ------------------------------------------------------------- quantized load
@pytest.mark.parametrize("fmt,max_err", [("int8", 0.05), ("nf4", 0.35)])
def test_quantized_moe_load(tiny_moe_dir, fmt, max_err):
    ref = _load(tiny_moe_dir)
    m = _load(tiny_moe_dir, fmt)
    layer = m.model.layers[0]
    assert isinstance(layer.self_attn.o_proj, QuantLinear)
    assert isinstance(layer.mlp.experts.down_proj, PackedExperts)
    assert isinstance(layer.mlp.experts.gate_up_proj, PackedExperts)
    assert type(m.lm_head) is torch.nn.Linear  # output head stays full precision
    assert m.config._experts_implementation == "eager"
    with torch.no_grad():
        lr, lq = ref(_ids()).logits.float(), m(_ids()).logits.float()
    assert ((lq - lr).norm() / lr.norm()) < max_err


def test_quantized_dense_load(tiny_llama_dir):
    ref = _load(tiny_llama_dir)
    m = _load(tiny_llama_dir, "int8")
    assert isinstance(m.model.layers[0].mlp.down_proj, QuantLinear)
    with torch.no_grad():
        lr, lq = ref(_ids()).logits.float(), m(_ids()).logits.float()
    assert ((lq - lr).norm() / lr.norm()) < 0.05


# ----------------------------------------------------------- packed experts
def test_moe_writers_and_neutral_install(tiny_moe):
    info = arch.describe(tiny_moe)
    assert info["packed_moe"] and info["writers"] == {arch.ATTN: 3, arch.MLP: 3 * 8}
    with torch.no_grad():
        ref = tiny_moe(_ids()).logits
    writers = delta.install(tiny_moe)
    assert len(writers) == 3 + 24
    assert {w.index for w in writers if w.component == arch.MLP} == set(range(8))
    with torch.no_grad():
        assert torch.allclose(tiny_moe(_ids()).logits, ref, atol=1e-5)


@pytest.mark.parametrize("row_norm", ["none", "full"])
def test_moe_in_memory_bake_equals_runtime(tiny_moe, row_norm):
    writers = delta.install(tiny_moe)
    mod = Abliteration(writers, _directions(3, 128), AbliterationSettings(row_normalization=row_norm), seed=1)
    assert mod.apply(_params(3)) == 27
    with torch.no_grad():
        runtime = tiny_moe(_ids()).logits
    baked = copy.deepcopy(tiny_moe)
    assert delta.bake(baked) == 27
    assert isinstance(baked.model.layers[0].mlp.experts.down_proj, torch.nn.Parameter)
    with torch.no_grad():
        out = baked(_ids()).logits
    assert torch.allclose(runtime, out, atol=1e-4, rtol=1e-4)
    mod.reset()
    with torch.no_grad():
        assert not torch.allclose(tiny_moe(_ids()).logits, out, atol=1e-3)


# ------------------------------------------------------------ streaming bake
def test_classify_keys():
    c = stream_bake.classify
    assert c("model.layers.3.self_attn.o_proj.weight", 8) == stream_bake.KeyInfo(3, arch.ATTN, "linear")
    assert c("model.layers.3.mlp.down_proj.weight", 8) == stream_bake.KeyInfo(3, arch.MLP, "linear")
    assert c("model.layers.3.mlp.experts.17.down_proj.weight", 8) == stream_bake.KeyInfo(3, arch.MLP, "expert", 17)
    assert c("model.layers.3.block_sparse_moe.experts.2.w2.weight", 8).expert == 2
    assert c("model.layers.3.mlp.shared_expert.down_proj.weight", 8).expert == arch.SHARED_EXPERT_INDEX
    assert c("model.layers.3.mlp.experts.down_proj", 8).kind == "packed"
    assert c("model.layers.3.mlp.up_proj.weight", 8) is None
    assert c("model.layers.9.self_attn.o_proj.weight", 8) is None  # MTP / beyond decoder
    assert c("model.vision_tower.encoder.layers.0.self_attn.out_proj.weight", 8) is None


@pytest.mark.parametrize("row_norm", ["none", "full"])
@pytest.mark.parametrize("fixture", ["tiny_moe_dir", "tiny_llama_dir"])
def test_stream_bake_matches_runtime(request, tmp_path, fixture, row_norm):
    src = request.getfixturevalue(fixture)
    model = _load(src)
    n_layers = len(arch.get_layers(model))
    hidden = model.config.hidden_size
    writers = delta.install(model)
    mod = Abliteration(writers, _directions(n_layers, hidden), AbliterationSettings(row_normalization=row_norm), seed=5)
    params = _params(n_layers)
    expected = mod.apply(params)
    with torch.no_grad():
        runtime = model(_ids()).logits.float()
    mod.reset()

    out = tmp_path / "baked"
    stats = stream_bake.bake_checkpoint(src, out, mod, params, n_layers, hidden, torch.device("cpu"))
    assert sum(stats.values()) == expected
    assert (out / "config.json").exists()
    with torch.no_grad():
        baked = _load(out)(_ids()).logits.float()
    # bf16 rounding of the merged weights is the only difference
    assert ((baked - runtime).norm() / runtime.norm()) < 0.02


def test_stream_bake_independent_of_search_quantization(tmp_path, tiny_moe_dir):
    """The exported checkpoint depends only on params + full-precision weights."""
    outs = []
    for q in ("none", "nf4"):
        model = _load(tiny_moe_dir, q)
        writers = delta.install(model)
        mod = Abliteration(writers, _directions(3, 128), AbliterationSettings(row_normalization="full"), seed=5)
        out = tmp_path / f"baked-{q}"
        stream_bake.bake_checkpoint(tiny_moe_dir, out, mod, _params(3), 3, 128, torch.device("cpu"))
        outs.append(out)
    from safetensors.torch import load_file

    a, b = load_file(outs[0] / "model.safetensors"), load_file(outs[1] / "model.safetensors")
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
