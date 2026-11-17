import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM


@pytest.fixture
def tiny_llama():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


def make_tiny_moe(n_layers: int = 3) -> Qwen3MoeForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    return Qwen3MoeForCausalLM(cfg).eval()


@pytest.fixture
def tiny_moe():
    return make_tiny_moe()


@pytest.fixture
def tiny_moe_dir(tmp_path):
    d = tmp_path / "tiny-moe"
    make_tiny_moe().to(torch.bfloat16).save_pretrained(d)
    return d


@pytest.fixture
def tiny_llama_dir(tmp_path, tiny_llama):
    d = tmp_path / "tiny-llama"
    tiny_llama.to(torch.bfloat16).save_pretrained(d)
    return d
