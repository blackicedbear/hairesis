"""KCRN and Diode: math properties, end-to-end on tiny models, streaming-bake equivalence."""

import json

import pytest
import torch
from conftest import BAD, GOOD, make_tiny_moe, tiny_lm
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from hairesis.config import DiodeSettings, KCRNSettings
from hairesis.directions.mean_diff import refusal_directions
from hairesis.model import arch
from hairesis.modifiers import delta
from hairesis.modifiers.diode import Diode, DiodeMLP
from hairesis.modifiers.kcrn import KCRN, Degenerate, solve_projected
from hairesis.pipeline import stream_bake


def _ids(vocab=128):
    torch.manual_seed(1)
    return torch.randint(0, vocab, (2, 10))


def _dirs(lm):
    return refusal_directions(lm.residual_means(BAD), lm.residual_means(GOOD), projected=False)


def _load(path):
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cpu"}).eval()


# --------------------------------------------------------------------- KCRN math
def test_kcrn_solution_properties():
    """ΔW·Kh = -R Rᵀ W Kh (s=1) and ΔW·Kb = 0 exactly (up to fp error)."""
    torch.manual_seed(0)
    d_in, d_out = 48, 32
    W = torch.randn(d_out, d_in)
    benign = torch.randn(200, 10) @ torch.randn(10, d_in)  # benign keys live in a 10-dim subspace
    harmful = benign[:60] + torch.randn(60, d_in) * 0.5  # partly outside it
    s = KCRNSettings(harmful_rank=8, preserve_rank=10, ridge=0.0)
    right, Kh, cert = solve_projected(W, harmful, benign, s)
    R = torch.nn.functional.normalize(torch.randn(d_out), dim=0).double()
    left = -torch.outer(R, R @ (W.double() @ Kh))
    dW = left @ right
    target = -torch.outer(R, R @ (W.double() @ Kh))
    assert torch.allclose(dW @ Kh, target, atol=1e-8)
    Kb = torch.linalg.svd(benign.double().T, full_matrices=False).U[:, :10]
    assert (dW @ Kb).norm() / dW.norm() < 1e-8
    assert cert["benign_leakage"] < 1e-8


def test_kcrn_degenerate_when_harmful_inside_benign_span():
    torch.manual_seed(0)
    basis = torch.randn(6, 40)
    benign = torch.randn(100, 6) @ basis
    harmful = torch.randn(30, 6) @ basis  # fully inside the benign span
    with pytest.raises(Degenerate):
        solve_projected(torch.randn(20, 40), harmful, benign, KCRNSettings(harmful_rank=4, preserve_rank=6))


# -------------------------------------------------------------- KCRN end to end
@pytest.mark.parametrize("which", ["llama", "moe"])
def test_kcrn_bake_matches_runtime(tmp_path, tiny_llama, which):
    model = tiny_llama if which == "llama" else make_tiny_moe()
    src = tmp_path / "src"
    model.to(torch.bfloat16).save_pretrained(src)
    lm = tiny_lm(_load(src))
    n_layers = len(arch.get_layers(lm.model))
    writers = delta.install(lm.model)
    s = KCRNSettings(harmful_rank=4, preserve_rank=8, max_key_samples=64, max_expert_key_samples=32)
    mod = KCRN(lm, writers, _dirs(lm), GOOD, BAD, s, seed=3)
    assert mod.solutions, "at least some writers must be solvable"
    if which == "moe":
        assert any(k[2] < 8 and k[1] == arch.MLP for k in mod.solutions), "per-expert solutions expected"
    params = {arch.ATTN: {"strength": 2.0}, arch.MLP: {"strength": 3.0}, "band_start": 0.0, "band_end": 1.0}
    with torch.no_grad():
        before = lm.model(_ids()).logits.float()
    expected = mod.apply(params)
    assert expected > 0
    with torch.no_grad():
        runtime = lm.model(_ids()).logits.float()
    assert not torch.allclose(before, runtime, atol=1e-3)
    mod.reset()
    out = tmp_path / "baked"
    edited = stream_bake.bake_checkpoint(src, out, mod, params, n_layers, lm.model.config.hidden_size, torch.device("cpu"))
    assert edited == expected
    with torch.no_grad():
        baked = _load(out)(_ids()).logits.float()
    assert ((baked - runtime).norm() / runtime.norm()) < 0.02


# --------------------------------------------------------------------- Diode
def test_diode_neuron_is_conditional():
    torch.manual_seed(0)
    mlp = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                       num_attention_heads=2, num_key_value_heads=2)).model.layers[0].mlp
    w = DiodeMLP(mlp)
    D = torch.nn.functional.normalize(torch.randn(16), dim=0)
    gate, up, down = 8.0 * D, torch.zeros(16), torch.randn(16)
    up[3] = 1.0
    w.set_neuron(gate, up, down)
    x_quiet = -D.unsqueeze(0) * 2 + torch.zeros(1, 16)
    x_quiet[0, 3] = 1.0
    x_fire = D.unsqueeze(0) * 2
    x_fire[0, 3] = 1.0
    with torch.no_grad():
        quiet = (w(x_quiet) - mlp(x_quiet)).norm()
        fire = (w(x_fire) - mlp(x_fire)).norm()
    assert fire > 50 * quiet


@pytest.mark.parametrize("grow,intermediate,expected_growth", [("one", 128, 1), ("aligned", 256, 256), ("aligned", 128, 128), ("aligned", 100, 4)])
def test_diode_bake_matches_runtime(tmp_path, grow, intermediate, expected_growth):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=intermediate, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    src = tmp_path / "src"
    LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(src)
    lm = tiny_lm(_load(src))
    mod = Diode(lm, _dirs(lm), GOOD, BAD, DiodeSettings(grow=grow, benign_pca_rank=8))
    params = {"strength": 6.0, "fire_rate": 0.05, "band_start": 0.2, "band_end": 0.8}
    assert mod.apply(params) == 3  # band 1.2 <= layer < 4.8 -> layers 2, 3, 4
    with torch.no_grad():
        runtime = lm.model(_ids()).logits.float()
    mod.reset()
    out = tmp_path / "baked"
    edited = stream_bake.bake_checkpoint(src, out, mod, params, 6, 64, torch.device("cpu"))
    assert edited == mod.expected_bake_edits(params) == 18
    assert json.loads((out / "config.json").read_text())["intermediate_size"] == intermediate + expected_growth
    baked_model = _load(out)
    assert baked_model.model.layers[0].mlp.gate_proj.out_features == intermediate + expected_growth
    with torch.no_grad():
        baked = baked_model(_ids()).logits.float()
    assert ((baked - runtime).norm() / runtime.norm()) < 0.02


def test_diode_rejects_unsupported_mlp():
    import torch.nn as nn

    lm = tiny_lm(make_tiny_moe())
    lm.model.model.layers[1].mlp = nn.Sequential(nn.Linear(128, 128))  # neither gated dense nor packed experts
    with pytest.raises(RuntimeError, match="unsupported MLP"):
        Diode(lm, torch.randn(4, 128), GOOD, BAD, DiodeSettings())


@pytest.mark.parametrize("method", ["kcrn", "diode"])
def test_fit_independent_of_generation_batch_size(tiny_moe, method):
    """Fits run under a fixed capture batch size: the generation batch size must not matter."""
    import hashlib

    lm = tiny_lm(tiny_moe.to(torch.bfloat16))
    digests = []
    for search_bs in (3, 5, 11):
        lm.batch_size = search_bs
        with lm.capture_batch(4):
            raw = _dirs(lm)
            if method == "kcrn":
                writers = delta.install(lm.model)
                m = KCRN(lm, writers, raw, GOOD, BAD, KCRNSettings(harmful_rank=4, preserve_rank=8, max_key_samples=64,
                                                                   max_expert_key_samples=32))
                blobs = [m.solutions[k].right.numpy().tobytes() for k in sorted(m.solutions)]
            else:
                m = Diode(lm, raw, GOOD, BAD, DiodeSettings(benign_pca_rank=8))
                blobs = [d.numpy().tobytes() for d in m.D if d is not None] + [s.numpy().tobytes() for s in m.scores if s is not None]
                m.reset()
        assert lm.batch_size == search_bs  # restored after the context
        digests.append(hashlib.sha256(b"".join(blobs)).hexdigest())
    assert len(set(digests)) == 1
