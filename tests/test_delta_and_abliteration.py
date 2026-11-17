import copy

import pytest
import torch

from hairesis import backend as hb
from hairesis.config import AbliterationSettings
from hairesis.model import arch
from hairesis.modifiers import delta
from hairesis.modifiers.abliteration import Abliteration, layer_weight


def _ids():
    torch.manual_seed(1)
    return torch.randint(0, 128, (3, 10))


def _params(n_layers, scope="global"):
    last = n_layers - 1
    comp = {"max_weight": 1.0, "max_weight_position": last / 2, "min_weight": 0.5, "min_weight_distance": last}
    return {"direction_scope": scope, "direction_index": last / 2, arch.ATTN: dict(comp), arch.MLP: dict(comp)}


def _directions(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(arch.get_layers(model)) + 1
    return torch.nn.functional.normalize(torch.randn(n, model.config.hidden_size, generator=g), dim=-1)


def test_arch_discovery(tiny_llama):
    info = arch.describe(tiny_llama)
    assert info == {"n_layers": 6, "writers": {arch.ATTN: 6, arch.MLP: 6}, "packed_moe": False}


def test_install_is_idempotent_and_neutral(tiny_llama):
    ids = _ids()
    with torch.no_grad():
        ref = tiny_llama(ids).logits
    w1 = delta.install(tiny_llama)
    w2 = delta.install(tiny_llama)
    assert len(w1) == len(w2) == 12
    assert all(a.target is b.target for a, b in zip(w1, w2))
    with torch.no_grad():
        assert torch.allclose(tiny_llama(ids).logits, ref)


def test_layer_weight_kernel():
    assert layer_weight(5, 1.2, 5.0, 0.4, 2.0) == pytest.approx(1.2)
    assert layer_weight(7, 1.2, 5.0, 0.4, 2.0) == pytest.approx(0.4)
    assert layer_weight(8, 1.2, 5.0, 0.4, 2.0) == 0.0


@pytest.mark.parametrize("row_norm", ["none", "full"])
@pytest.mark.parametrize("scope", ["global", "per_layer"])
def test_bake_equals_runtime_delta(tiny_llama, row_norm, scope):
    """What you optimize is what you ship: baked weights == runtime deltas."""
    ids = _ids()
    writers = delta.install(tiny_llama)
    mod = Abliteration(writers, _directions(tiny_llama), AbliterationSettings(row_normalization=row_norm), seed=3)
    mod.apply(_params(6, scope))
    with torch.no_grad():
        runtime = tiny_llama(ids).logits
    baked_model = copy.deepcopy(tiny_llama)
    assert delta.bake(baked_model) > 0
    assert not any(isinstance(m, delta.DeltaLinear) for m in baked_model.modules())
    with torch.no_grad():
        baked = baked_model(ids).logits
    assert torch.allclose(runtime, baked, atol=1e-4, rtol=1e-4)
    # And the edit actually changes the model.
    mod.reset()
    with torch.no_grad():
        assert not torch.allclose(tiny_llama(ids).logits, baked, atol=1e-3)


def test_rank1_edit_removes_direction(tiny_llama):
    """With weight 1, the edited writer's output has no component along v."""
    writers = delta.install(tiny_llama)
    dirs = _directions(tiny_llama)
    mod = Abliteration(writers, dirs, AbliterationSettings(row_normalization="none"))
    params = _params(6, "per_layer")
    for comp in (arch.ATTN, arch.MLP):
        params[comp].update(max_weight=1.0, min_weight=1.0, min_weight_distance=10.0)
    mod.apply(params)
    w = writers[0]
    x = torch.randn(4, w.target.in_features)
    with torch.no_grad():
        y = w.target(x)
    v = dirs[w.layer + 1]
    assert (y @ v).abs().max() < 1e-4


def test_mpoa_preserves_row_norms(tiny_llama):
    writers = delta.install(tiny_llama)
    mod = Abliteration(
        writers, _directions(tiny_llama), AbliterationSettings(row_normalization="full", full_normalization_rank=3)
    )
    mod.apply(_params(6))
    for w in writers:
        if w.target.active:
            W = w.target.dense_weight()
            new = W + w.target.delta()
            # Rank-3 compression of the dense delta: norms approximately preserved.
            rel = ((new.norm(dim=1) - W.norm(dim=1)).abs() / W.norm(dim=1)).max()
            assert rel < 0.05


@pytest.mark.gpu
def test_bake_equivalence_on_accelerator(tiny_llama):
    be = hb.detect()
    if not be.is_accelerator:
        pytest.skip("no accelerator")
    model = tiny_llama.to(be.device)
    ids = _ids().to(be.device)
    writers = delta.install(model)
    Abliteration(writers, _directions(model), AbliterationSettings()).apply(_params(6))
    with torch.no_grad():
        runtime = model(ids).logits.cpu()
    delta.bake(model)
    with torch.no_grad():
        baked = model(ids).logits.cpu()
    assert torch.allclose(runtime, baked, atol=1e-3, rtol=1e-3)
