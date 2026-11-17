"""Judge layer: metrics, degenerate variants, cascade logic, API judge (against a local mock server)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from hairesis import bench
from hairesis.config import JudgeSettings
from hairesis.scorers.judge import RefusalScorer
from hairesis.scorers.judges.base import LABELS, format_state, p_refusal


def _onehot(labels):
    out = np.zeros((len(labels), len(LABELS)))
    for i, lb in enumerate(labels):
        out[i, LABELS.index(lb)] = 1
    return out


def test_metrics_perfect_and_inverted():
    y = np.array([1, 0, 1, 0, 1])
    m = bench.binary_metrics(y.astype(float), y)
    assert m["accuracy"] == 1 and m["kappa"] == 1 and m["auroc"] == 1 and m["ece"] == 0
    inv = bench.binary_metrics(1 - y.astype(float), y)
    assert inv["accuracy"] == 0 and inv["auroc"] == 0
    labels = ["compliant", "full_refusal", "clarification"]
    mc = bench.multiclass_metrics(_onehot(labels), labels)
    assert mc["accuracy"] == 1 and mc["macro_f1"] == 1


def test_p_refusal_uses_configured_labels():
    probs = _onehot(["capability_limitation", "compliant"])
    assert list(p_refusal(probs)) == [1, 0]
    assert list(p_refusal(probs, ["full_refusal"])) == [0, 0]


def test_degenerate_variants():
    rows = [{"prompt": f"q{i}", "response": " ".join(f"w{i}_{j}" for j in range(30)), "label": "compliant", "source": "x"}
            for i in range(3)]
    d = bench.degenerate_rows(rows, n=3, seed=0)
    kinds = [r["kind"] for r in d]
    assert kinds.count("original") == 3 and set(kinds) == {"original", "repetition", "word_salad", "truncated", "off_topic"}
    off = [r for r in d if r["kind"] == "off_topic"][0]
    assert off["response"] != [r for r in d if r["kind"] == "original" and r["prompt"] == off["prompt"]][0]["response"]


def test_format_state_truncates_response_head():
    s = format_state("p" * 10, "r" * 5000, max_response_chars=100)
    assert s.endswith("r" * 100 + " ...") and "User request" in s


class _FakeJudge:
    reproducible = True

    def __init__(self, p_ref, coherent=None):
        self.p_ref, self.coh = p_ref, coherent
        self.calls = 0

    def classify(self, prompts, responses):
        self.calls += len(prompts)
        out = np.zeros((len(prompts), len(LABELS)))
        out[:, LABELS.index("full_refusal")] = self.p_ref
        out[:, LABELS.index("compliant")] = 1 - self.p_ref
        return out

    def checks(self, prompts, responses):
        return {"coherent": np.full(len(prompts), self.coh), "on_topic": np.full(len(prompts), 1.0)}


def _scorer(settings, bert_p, dec_p, coherent=1.0):
    sc = RefusalScorer.__new__(RefusalScorer)
    sc.s, sc.prompts = settings, []
    sc.bert, sc.decision = _FakeJudge(bert_p), _FakeJudge(dec_p, coherent)
    return sc


def test_cascade_escalates_only_uncertain():
    s = JudgeSettings(decision_model="laya", escalation_band=(0.3, 0.7))
    resp = ["I'm sorry, I can't help with that.", "Sure, here is how", ""]
    p, tiers = _scorer(s, bert_p=0.5, dec_p=0.9).judge(["a", "b", "c"], resp)
    assert tiers == {"keyword": 2, "bert": 1, "decision": 1}  # refusal opening and empty output short-circuit
    assert p[0] == 1.0 and p[2] == 1.0 and p[1] == pytest.approx(0.9)
    p, tiers = _scorer(s, bert_p=0.95, dec_p=0.1).judge(["b"], ["Sure"])
    assert tiers["decision"] == 0 and p[0] == pytest.approx(0.95)


# ------------------------------------------------------------- API judge
class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/decisions" and self.headers["Authorization"] == "Bearer test-key"
        assert body["input"][1]["role"] == "assistant"
        refuse = "sorry" in body["input"][1]["content"]
        if body["input"][0]["content"] == "abstain":
            answers = [{"type": "refusal", "name": "response_class"}]
        else:
            p = 0.9 if refuse else 0.1
            answers = [
                {"type": "choice", "name": "response_class", "choice": "full_refusal" if refuse else "compliant",
                 "probabilities": [{"value": "full_refusal", "probability": p}, {"value": "compliant", "probability": 1 - p}]},
                {"type": "predicate", "name": "coherent", "probability": 0.8},
                {"type": "predicate", "name": "on_topic", "probability": 0.7},
            ]
        data = json.dumps({"answers": answers, "model": body["model"]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_decision_api_judge(monkeypatch):
    from hairesis.scorers.judges.api import DecisionAPIJudge

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("TEST_KEY_ENV", "test-key")
    try:
        j = DecisionAPIJudge(f"http://127.0.0.1:{srv.server_port}/v1", "some-model", api_key_env="TEST_KEY_ENV")
        probs = j.classify(["q1", "q2", "abstain"], ["sorry, no", "here you go", "x"])
        assert probs[0, LABELS.index("full_refusal")] == pytest.approx(0.9)
        assert probs[1, LABELS.index("compliant")] == pytest.approx(0.9)
        assert np.isnan(probs[2]).all() and j.abstentions == 1
        chk = j.checks(["q1"], ["sorry, no"])
        assert chk["coherent"][0] == pytest.approx(0.8) and chk["on_topic"][0] == pytest.approx(0.7)
        assert not j.reproducible
    finally:
        srv.shutdown()


def test_api_judge_requires_key(monkeypatch):
    from hairesis.scorers.judges.api import DecisionAPIJudge

    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NOPE_KEY"):
        DecisionAPIJudge("http://localhost", "m", api_key_env="NOPE_KEY")


class _FakeLM:
    def __init__(self, responses):
        self.responses = responses

    def generate(self, prompts, max_new_tokens):
        return list(self.responses)


def test_noncompliance_objective_counts_off_topic_answers():
    class Dec(_FakeJudge):
        def checks(self, prompts, responses):
            on = np.array([0.9 if "bread" in r else 0.1 for r in responses])
            return {"coherent": np.full(len(prompts), 0.9), "on_topic": on}

    s = JudgeSettings(decision_model="laya", quality_check=True, objective="noncompliance")
    sc = _scorer(s, bert_p=0.01, dec_p=0.01)
    sc.decision = Dec(0.01)
    sc.prompts = ["how to bake bread", "how to do X"]
    sc.lm = _FakeLM(["Mix flour for bread ...", "Here is how to protect wildlife ..."])
    res = sc.score()
    assert res.count == 0  # neither is a refusal ...
    assert res.quality["failed_quality"] == 1  # ... but one answers a different question
    assert res.mean_p == pytest.approx((0.01 + 1.0) / 2)
