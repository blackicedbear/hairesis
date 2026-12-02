"""Save / upload logic after the search (heretic-style menus, headless flags)."""

import json

import torch
from conftest import tiny_lm
from safetensors.torch import load_file
from test_delta_and_abliteration import _directions, _params

from hairesis import actions
from hairesis import backend as hb
from hairesis.config import AbliterationSettings, Settings
from hairesis.modifiers import delta
from hairesis.modifiers.abliteration import Abliteration
from hairesis.search.study import Candidate


def _session(model_dir, tmp_path, **settings):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, device_map={"": "cpu"})
    lm = tiny_lm(model)
    mod = Abliteration(delta.install(lm.model), _directions(lm.model), AbliterationSettings(row_normalization="none"))
    s = Settings(model={"id": str(model_dir)}, output_dir=str(tmp_path / "out"), non_interactive=True, **settings)
    sess = actions.Session(settings=s, lm=lm, modifier=mod, backend=hb.detect("cpu"), n_layers=6,
                           baseline={"count": 9, "total": 10, "mean_p": 0.9})
    cand = Candidate(7, kl=0.01, p_refusal=0.1, refusals=1, total=10, params=_params(6),
                     long={"refusals": 2, "degenerate": 0, "total": 10, "tokens": 160, "prefix": None})
    return sess, cand


def test_check_directory_rules(tiny_llama_dir, tmp_path):
    sess, _ = _session(tiny_llama_dir, tmp_path)
    assert actions.check_directory(sess, tmp_path / "new", False)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("keep me")
    assert not actions.check_directory(sess, foreign, False)
    assert (foreign / "notes.txt").exists()  # never deleted
    assert not actions.check_directory(sess, tiny_llama_dir, False)  # the source model
    assert not actions.check_directory(sess, tiny_llama_dir / "sub", False)
    prev = tmp_path / "prev"
    prev.mkdir()
    (prev / "hairesis_report.json").write_text("{}")
    assert actions.check_directory(sess, prev, False) and not prev.exists()  # previous export replaced


def test_headless_save_full_and_lora(tiny_llama_dir, tmp_path):
    sess, cand = _session(tiny_llama_dir, tmp_path, action="save", export_strategy="both",
                          save_directory=str(tmp_path / "mine"))
    assert actions.headless(sess, cand) == 0
    full, lora = tmp_path / "mine", tmp_path / "mine-lora"
    rep = json.loads((full / "hairesis_report.json").read_text())
    assert rep["trial"] == 7 and rep["export"] == "full" and rep["edited_tensors"] == 12
    assert (lora / "adapter_config.json").exists() and json.loads((lora / "hairesis_report.json").read_text())["export"] == "lora"
    card = (full / "README.md").read_text()
    assert card.startswith("---\n") and "hairesis" in card and "trial 7" in card and "2/10" in card
    assert "base_model" not in card  # a local path is not a Hub id
    # the saved weights are the edited ones, the source is untouched
    src = load_file(tiny_llama_dir / "model.safetensors")
    out = load_file(full / "model.safetensors")
    key = "model.layers.3.mlp.down_proj.weight"
    assert not torch.equal(src[key], out[key])


def test_headless_default_directory_and_no_action(tiny_llama_dir, tmp_path):
    sess, cand = _session(tiny_llama_dir, tmp_path, action="none")
    assert actions.headless(sess, cand) == 0 and not (tmp_path / "out").exists()
    sess, cand = _session(tiny_llama_dir, tmp_path, action="save")
    assert actions.headless(sess, cand) == 0
    assert (tmp_path / "out" / "tiny-llama-hairesis" / "model.safetensors").exists()


def test_failed_action_is_reported_not_raised(tiny_llama_dir, tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "x").write_text("x")
    sess, cand = _session(tiny_llama_dir, tmp_path, action="save", save_directory=str(foreign))
    assert actions.headless(sess, cand) == 0  # refused politely, nothing written
    assert sorted(p.name for p in foreign.iterdir()) == ["x"]
    sess, cand = _session(tiny_llama_dir, tmp_path, action="save", save_directory=str(tmp_path / "ok"))
    sess.modifier.expected_bake_edits = lambda p: 1 / 0  # any exception inside an action
    assert actions.headless(sess, cand) == 1


def test_model_card_merges_front_matter(tiny_llama_dir, tmp_path):
    sess, cand = _session(tiny_llama_dir, tmp_path)
    sess.settings.model.id = "org/base"
    base = "---\nlicense: apache-2.0\ntags:\n- text-generation\n---\n\n# Base model\nOriginal text."
    card = actions.model_card(sess, cand, "lora", base)
    import yaml

    meta = yaml.safe_load(card.split("---")[1])
    assert meta["license"] == "apache-2.0" and meta["base_model"] == "org/base" and meta["library_name"] == "peft"
    assert meta["tags"] == ["text-generation", "hairesis", "abliterated"]
    assert "LoRA adapter for [org/base]" in card and card.rstrip().endswith("Original text.")


def test_diode_strategy_falls_back_to_full(tiny_llama_dir, tmp_path):
    sess, _ = _session(tiny_llama_dir, tmp_path, export_strategy="lora")
    sess.modifier.name = "diode"
    assert actions._headless_strategy(sess) == "full"


def test_flat_params():
    rows = dict(actions.flat_params({"scope": "global", "attn": {"max_weight": 1.23456, "pos": 3}}))
    assert rows == {"scope": "global", "attn.max_weight": "1.235", "attn.pos": "3"}
