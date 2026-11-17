"""Diode on MoE models: neuron in every routed expert; runtime == baked checkpoint for all expert layouts."""

import json

import pytest
import torch
from conftest import BAD, GOOD, tiny_lm
from transformers import AutoModelForCausalLM

from hairesis.config import DiodeSettings
from hairesis.directions.mean_diff import refusal_directions
from hairesis.model import arch
from hairesis.modifiers.diode import Diode
from hairesis.pipeline import stream_bake


def _ids():
    torch.manual_seed(1)
    return torch.randint(0, 128, (2, 10))


def _load(path, **kw):
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cpu"}, **kw).eval()


COMMON = dict(vocab_size=128, hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)


def _qwen3_moe(moe_i):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    return Qwen3MoeForCausalLM(Qwen3MoeConfig(**COMMON, intermediate_size=192, moe_intermediate_size=moe_i,
                                              num_hidden_layers=3, num_experts=8, num_experts_per_tok=2,
                                              mlp_only_layers=[0], norm_topk_prob=True))


def _mixtral(moe_i):
    from transformers import MixtralConfig, MixtralForCausalLM
    return MixtralForCausalLM(MixtralConfig(**COMMON, intermediate_size=moe_i, num_hidden_layers=3,
                                            num_local_experts=4, num_experts_per_tok=2))


def _olmoe(moe_i):
    from transformers import OlmoeConfig, OlmoeForCausalLM
    return OlmoeForCausalLM(OlmoeConfig(**COMMON, intermediate_size=moe_i, num_hidden_layers=3, num_experts=8,
                                        num_experts_per_tok=2, norm_topk_prob=False))


def _granite(moe_i):
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM
    return GraniteMoeForCausalLM(GraniteMoeConfig(**COMMON, intermediate_size=moe_i, num_hidden_layers=3,
                                                  num_local_experts=4, num_experts_per_tok=2, residual_multiplier=0.5))


def _deepseek(moe_i):
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
    cfg = DeepseekV3Config(**{k: v for k, v in COMMON.items() if k != "num_key_value_heads"},
                           num_key_value_heads=4, intermediate_size=192, moe_intermediate_size=moe_i,
                           num_hidden_layers=3, n_routed_experts=8, num_experts_per_tok=2, n_shared_experts=1,
                           first_k_dense_replace=1, n_group=1, topk_group=1, routed_scaling_factor=2.5,
                           q_lora_rank=None, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32)
    return DeepseekV3ForCausalLM(cfg)


BUILDERS = {"qwen3_moe": _qwen3_moe, "mixtral": _mixtral, "olmoe": _olmoe, "granite": _granite, "deepseek_v3": _deepseek}


@pytest.mark.parametrize("arch_name", list(BUILDERS))
@pytest.mark.parametrize("moe_i", [64, 256])
@pytest.mark.parametrize("grow", ["aligned", "one"])
def test_diode_moe_bake_matches_runtime(tmp_path, arch_name, moe_i, grow):
    torch.manual_seed(0)
    src = tmp_path / "src"
    BUILDERS[arch_name](moe_i).to(torch.bfloat16).save_pretrained(src)
    lm = tiny_lm(_load(src))
    n_layers = len(arch.get_layers(lm.model))
    raw = refusal_directions(lm.residual_means(BAD), lm.residual_means(GOOD), projected=False)
    mod = Diode(lm, raw, GOOD, BAD, DiodeSettings(benign_pca_rank=8, grow=grow))
    assert mod.summary()["moe_layers"] >= 2
    params = {"strength": 6.0, "fire_rate": 0.1, "band_start": 0.0, "band_end": 1.0}
    with torch.no_grad():
        before = lm.model(_ids()).logits.float()
    assert mod.apply(params) == n_layers
    with torch.no_grad():
        runtime = lm.model(_ids()).logits.float()
    assert not torch.allclose(before, runtime, atol=1e-3), "the neuron must change the output"
    mod.reset()
    with torch.no_grad():
        assert torch.allclose(lm.model(_ids()).logits.float(), before), "reset must restore the model"

    out = tmp_path / "baked"
    edited = stream_bake.bake_checkpoint(src, out, mod, params, n_layers, 128, torch.device("cpu"))
    assert edited > 0
    cfg = json.loads((out / "config.json").read_text())
    G = __import__("math").gcd(moe_i, 256) if grow == "aligned" else 8
    expert_key = "moe_intermediate_size" if "moe_intermediate_size" in cfg else "intermediate_size"
    assert cfg[expert_key] == moe_i + G
    baked = _load(out)
    with torch.no_grad():
        out_logits = baked(_ids()).logits.float()
    assert ((out_logits - runtime).norm() / runtime.norm()) < 0.03


def test_diode_moe_quantized_runtime(tmp_path):
    """The neuron is appended after dequantization (nf4 packed experts)."""
    from hairesis.quant.hf import HairesisQuantConfig

    src = tmp_path / "src"
    _qwen3_moe(64).to(torch.bfloat16).save_pretrained(src)
    lm = tiny_lm(_load(src, quantization_config=HairesisQuantConfig(fmt="nf4")))
    raw = refusal_directions(lm.residual_means(BAD), lm.residual_means(GOOD), projected=False)
    mod = Diode(lm, raw, GOOD, BAD, DiodeSettings(benign_pca_rank=8))
    with torch.no_grad():
        before = lm.model(_ids()).logits.float()
    mod.apply({"strength": 6.0, "fire_rate": 0.1, "band_start": 0.0, "band_end": 1.0})
    with torch.no_grad():
        after = lm.model(_ids()).logits.float()
    assert torch.isfinite(after).all() and not torch.allclose(before, after, atol=1e-3)
