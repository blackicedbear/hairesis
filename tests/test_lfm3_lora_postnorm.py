"""Hybrid conv/attention + sandwich-norm models (LFM3), post-norm-aware edits, LoRA export."""

import json

import pytest
import torch
from conftest import BAD, GOOD, tiny_lm
from transformers import AutoModelForCausalLM
from transformers.models.lfm3.configuration_lfm3 import Lfm3Config
from transformers.models.lfm3.modeling_lfm3 import Lfm3ForCausalLM

from hairesis.config import AbliterationSettings, DiodeSettings, KCRNSettings
from hairesis.directions.mean_diff import refusal_directions
from hairesis.model import arch
from hairesis.modifiers import delta
from hairesis.modifiers.abliteration import Abliteration
from hairesis.modifiers.diode import Diode
from hairesis.modifiers.kcrn import KCRN
from hairesis.pipeline import stream_bake
from hairesis.pipeline.lora_export import export_lora


def make_tiny_lfm3(intermediate: int = 256) -> Lfm3ForCausalLM:
    torch.manual_seed(0)
    cfg = Lfm3Config(
        vocab_size=128, hidden_size=64, intermediate_size=intermediate, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
        layer_types=["conv", "full_attention", "conv", "sliding_attention"], sliding_window=8,
        use_sandwich_norm=True, conv_L_cache=3, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = Lfm3ForCausalLM(cfg).eval()
    with torch.no_grad():  # non-trivial norm scales, otherwise the post-norm fix is invisible
        for n, p in model.named_parameters():
            if n.endswith("norm.weight"):
                p.copy_(torch.rand_like(p) * 1.5 + 0.25)
    return model


def _ids():
    torch.manual_seed(1)
    return torch.randint(0, 128, (2, 10))


def _load(path):
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cpu"}).eval()


@pytest.fixture
def lfm3_dir(tmp_path):
    d = tmp_path / "lfm3"
    make_tiny_lfm3().to(torch.bfloat16).save_pretrained(d)
    return d


def _post(model):
    return [arch.post_writer_scales(layer) for layer in arch.get_layers(model)]


def test_lfm3_writers_and_post_norms():
    m = make_tiny_lfm3()
    writers = [arch.get_layer_writers(layer) for layer in arch.get_layers(m)]
    assert all(len(w[arch.ATTN]) == 1 and len(w[arch.MLP]) == 1 for w in writers)  # conv.out_proj / o_proj, w2
    assert writers[0][arch.ATTN][0] is m.model.layers[0].conv.out_proj
    assert writers[1][arch.ATTN][0] is m.model.layers[1].self_attn.o_proj
    post = _post(m)
    assert all(p[arch.ATTN] is not None and p[arch.MLP] is not None for p in post)
    attr, mlp, names = arch.gated_mlp(m.model.layers[0])
    assert attr == "feed_forward" and names == ("w1", "w3", "w2")


def test_postnorm_edit_removes_direction_from_residual_contribution():
    """With weight 1, the *normalized* writer output has no component along v."""
    m = make_tiny_lfm3()
    layer = m.model.layers[1]
    norm = layer.post_operator_norm
    writers = delta.install(m)
    v = torch.nn.functional.normalize(torch.randn(64), dim=0)
    dirs = v.repeat(5, 1)
    comp = {"max_weight": 1.0, "max_weight_position": 1.0, "min_weight": 1.0, "min_weight_distance": 10.0}
    params = {"direction_scope": "per_layer", "direction_index": 1.0, arch.ATTN: comp, arch.MLP: comp}
    x = torch.randn(3, 64)
    with torch.no_grad():
        before = (norm(layer.self_attn.o_proj(x)) @ v).abs().mean()
        Abliteration(writers, dirs, AbliterationSettings(projected=False), post_scales=None).apply(params)
        naive = (norm(layer.self_attn.o_proj(x)) @ v).abs().mean()
        delta.reset(writers)
        Abliteration(writers, dirs, AbliterationSettings(projected=False), post_scales=_post(m)).apply(params)
        aware = (norm(layer.self_attn.o_proj(x)) @ v).abs().mean()
    assert aware < 1e-4 * before
    assert naive > 0.05 * before  # the naive projection leaves a sizeable component after the norm


@pytest.mark.parametrize("method", ["abliteration", "kcrn", "diode"])
def test_lfm3_bake_matches_runtime(tmp_path, lfm3_dir, method):
    lm = tiny_lm(_load(lfm3_dir))
    post = _post(lm.model)
    raw = refusal_directions(lm.residual_means(BAD), lm.residual_means(GOOD), projected=False)
    if method == "abliteration":
        mod = Abliteration(delta.install(lm.model), raw, AbliterationSettings(), post_scales=post)
        comp = {"max_weight": 1.2, "max_weight_position": 1.5, "min_weight": 0.6, "min_weight_distance": 4.0}
        params = {"direction_scope": "global", "direction_index": 1.5, arch.ATTN: comp, arch.MLP: comp}
    elif method == "kcrn":
        mod = KCRN(lm, delta.install(lm.model), raw, GOOD, BAD,
                   KCRNSettings(harmful_rank=4, preserve_rank=8, max_key_samples=64), post_scales=post)
        params = {arch.ATTN: {"strength": 2.0}, arch.MLP: {"strength": 2.0}, "band_start": 0.0, "band_end": 1.0}
    else:
        mod = Diode(lm, raw, GOOD, BAD, DiodeSettings(benign_pca_rank=8), post_scales=post)
        params = {"strength": 6.0, "fire_rate": 0.05, "band_start": 0.0, "band_end": 1.0}
    assert mod.apply(params) > 0
    with torch.no_grad():
        runtime = lm.model(_ids()).logits.float()
    mod.reset()
    out = tmp_path / "baked"
    edited = stream_bake.bake_checkpoint(lfm3_dir, out, mod, params, 4, 64, torch.device("cpu"))
    assert edited == mod.expected_bake_edits(params)
    if method == "diode":
        assert json.loads((out / "config.json").read_text())["intermediate_size"] == 256 + 256
    with torch.no_grad():
        baked = _load(out)(_ids()).logits.float()
    assert ((baked - runtime).norm() / runtime.norm()) < 0.03


@pytest.mark.parametrize("method", ["abliteration-mpoa", "kcrn"])
def test_lora_export_matches_runtime(tmp_path, lfm3_dir, method):
    peft = pytest.importorskip("peft")
    lm = tiny_lm(_load(lfm3_dir))
    post = _post(lm.model)
    raw = refusal_directions(lm.residual_means(BAD), lm.residual_means(GOOD), projected=False)
    writers = delta.install(lm.model)
    if method == "kcrn":
        mod = KCRN(lm, writers, raw, GOOD, BAD, KCRNSettings(harmful_rank=4, preserve_rank=8, max_key_samples=64),
                   post_scales=post)
        params = {arch.ATTN: {"strength": 2.0}, arch.MLP: {"strength": 2.0}, "band_start": 0.0, "band_end": 1.0}
    else:
        mod = Abliteration(writers, raw, AbliterationSettings(row_normalization="full"), post_scales=post)
        comp = {"max_weight": 1.2, "max_weight_position": 1.5, "min_weight": 0.6, "min_weight_distance": 4.0}
        params = {"direction_scope": "global", "direction_index": 1.5, arch.ATTN: comp, arch.MLP: comp}
    mod.apply(params)
    with torch.no_grad():
        runtime = lm.model(_ids()).logits.float()
    info = export_lora(lm.model, writers, tmp_path / "lora", str(lfm3_dir))
    assert info["modules"] > 0
    mod.reset()
    base = _load(lfm3_dir).float()
    peft_model = peft.PeftModel.from_pretrained(base, str(tmp_path / "lora")).eval()
    with torch.no_grad():
        via_lora = peft_model(_ids()).logits.float()
    assert ((via_lora - runtime).norm() / runtime.norm()) < 0.02


def test_lora_export_rejects_nothing_applied(tmp_path, lfm3_dir):
    lm = tiny_lm(_load(lfm3_dir))
    writers = delta.install(lm.model)
    with pytest.raises(RuntimeError, match="No active"):
        export_lora(lm.model, writers, tmp_path / "lora", "x")


def test_verify_kl_zero_for_identical_and_positive_for_edited(lfm3_dir):
    from hairesis.verify import kl_stats, reply_ids

    lm = tiny_lm(_load(lfm3_dir).float())
    lm.tokenizer = type("T", (), {"pad_token_id": 0, "eos_token_id": 2})()
    seqs = reply_ids(lm, GOOD[:6], 8)
    same = kl_stats(lm.model, lm.model, seqs, 0, torch.device("cpu"))
    assert same["kl_full_reply"] < 1e-6 and same["reply_tokens"] > 0
    other = make_tiny_lfm3().float()
    with torch.no_grad():
        other.model.layers[1].self_attn.o_proj.weight.mul_(1.5)
    assert kl_stats(lm.model, other, seqs, 0, torch.device("cpu"))["kl_full_reply"] > 1e-5


def test_classify_conv_writer_key():
    info = stream_bake.classify("model.layers.0.conv.out_proj.weight", 4)
    assert info == stream_bake.KeyInfo(0, arch.ATTN, "linear")
    assert stream_bake.classify("model.layers.0.conv.conv.weight", 4) is None


def test_reply_kl_scorer(lfm3_dir):
    from hairesis.scorers.kl import ReplyKL

    lm = tiny_lm(_load(lfm3_dir).float())
    lm.tokenizer = type("T", (), {"pad_token_id": 0, "eos_token_id": 2})()
    kl = ReplyKL(lm, GOOD[:6], n_tokens=6)
    assert kl.score() < 1e-3  # unchanged model (fp16-cached baseline)
    writers = delta.install(lm.model)
    raw = refusal_directions(lm.residual_means(BAD), lm.residual_means(GOOD), projected=False)
    comp = {"max_weight": 1.5, "max_weight_position": 1.5, "min_weight": 1.5, "min_weight_distance": 4.0}
    Abliteration(writers, raw, AbliterationSettings(), post_scales=_post(lm.model)).apply(
        {"direction_scope": "global", "direction_index": 1.5, arch.ATTN: comp, arch.MLP: comp})
    assert kl.score() > 1e-3
