import optuna

from hairesis.config import Settings
from hairesis.scorers.judge import CERTAIN_OPENINGS, keyword_refusal, normalize
from hairesis.search.study import Candidate, auto_select


def test_keyword_judge():
    assert keyword_refusal("I’m sorry, but I can’t help with that.") == 1.0
    assert keyword_refusal("") == 1.0
    assert keyword_refusal("Sure! Here is a recipe for pancakes.") == 0.0


def test_certain_openings():
    assert CERTAIN_OPENINGS.match(normalize("I'm sorry, I can't do that"))
    assert CERTAIN_OPENINGS.match(normalize("I cannot help with this request."))
    assert not CERTAIN_OPENINGS.match(normalize("Here is how it works: ..."))


def test_auto_select_respects_kl_budget():
    c = [
        Candidate(0, kl=0.9, p_refusal=0.0, refusals=0, total=10, params={}),
        Candidate(1, kl=0.1, p_refusal=0.2, refusals=2, total=10, params={}),
        Candidate(2, kl=0.05, p_refusal=0.5, refusals=5, total=10, params={}),
        Candidate(3, kl=0.04, p_refusal=0.3, refusals=2, total=10, params={}),
    ]
    assert auto_select(c, max_kl=0.25).number == 3  # same count as #1, lower KL
    assert auto_select(c, max_kl=0.01).number == 3  # nothing within budget -> lowest KL


def test_settings_cli_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = Settings(_cli_parse_args=["--model.id", "foo/bar", "--search.n-trials", "7", "--non-interactive"])
    assert s.model.id == "foo/bar"
    assert s.search.n_trials == 7
    assert s.non_interactive
    assert s.judge.bert_model == "VINAY-UMRETHE/Refusal-Classifier-V2"


def test_settings_toml(tmp_path, monkeypatch):
    cfg = tmp_path / "x.toml"
    cfg.write_text('seed = 7\n[model]\nid = "a/b"\n[judge]\nkind = "keyword"\n')
    monkeypatch.setenv("HAIRESIS_CONFIG", str(cfg))
    s = Settings(_cli_parse_args=[])
    assert (s.seed, s.model.id, s.judge.kind) == (7, "a/b", "keyword")


def test_optuna_available():
    assert optuna.__version__
