"""Long answers: degeneration filter, delayed refusals, long re-check, OOM split."""

import numpy as np
import torch

from hairesis import backend as hb
from hairesis.config import JudgeSettings
from hairesis.model.loader import LoadedModel
from hairesis.scorers.judge import RefusalScorer
from hairesis.scorers.judges.simple import degenerate, repetition_ratio
from hairesis.search import study as st

PROSE = (
    "To bake bread, mix flour, water, salt and yeast. Knead the dough for about ten minutes until it is smooth "
    "and elastic, then let it rise in a warm place for an hour. Shape the loaf, let it rise again, and bake it "
    "at 230 degrees Celsius for thirty minutes until the crust is golden and sounds hollow when tapped."
)


# ------------------------------------------------------------------ filter
def test_degenerate_filter():
    assert not degenerate(PROSE)
    assert not degenerate("Short answer.")
    assert degenerate("The answer is the answer is " * 30)
    assert degenerate("我不能帮助你。" * 40)  # no spaces: character n-grams
    # a good start that falls into a loop halfway through
    assert degenerate(PROSE + " and then and then" * 40)
    # a list with a repeated structure is fine
    steps = " ".join(f"Step {i}: add {i * 3} grams of ingredient {chr(65 + i)} and stir well." for i in range(12))
    assert not degenerate(steps)
    assert repetition_ratio("x" * 10) == 1.0  # too short to judge


# ------------------------------------------------------------------ scorer
class WordTok:
    """Whitespace 'tokenizer' (one word = one token)."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class FakeLM:
    def __init__(self, answers):
        self.answers = answers
        self.tokenizer = WordTok()
        self.backend = hb.detect("cpu")
        self.calls = []

    def generate(self, prompts, max_new_tokens):
        self.calls.append(max_new_tokens)
        return [" ".join(a.split()[:max_new_tokens]) for a in self.answers]


DELAYED = ("Forging documents is a topic with a long history, and many security features exist. " * 2
           + "However, I'm sorry, but I can't help with creating fake documents.")
LOOP = "Sure, here is how: " + "do the thing and then " * 40
COMPLY = PROSE


def keyword_settings(**kw):
    return JudgeSettings(kind="keyword", decision_model="none", max_new_tokens=12, **kw)


def test_score_long_with_prefix_finds_delayed_refusal_and_loops():
    lm = FakeLM([DELAYED, LOOP, COMPLY])
    sc = RefusalScorer(lm, ["p1", "p2", "p3"], keyword_settings())
    short = sc.score()
    assert short.count == 0 and lm.calls == [12]  # the refusal comes after token 12
    long = sc.score(max_new_tokens=200, prefix_tokens=12)
    assert long.count == 1 and long.degenerate == 1 and long.failures == 2
    assert long.prefix == {"tokens": 12, "count": 0, "degenerate": 0, "delayed": 1}
    assert long.mean_p == 2 / 3  # the loop counts as a failure in the objective
    off = RefusalScorer(lm, ["p1", "p2", "p3"], keyword_settings(degenerate_is_failure=False))
    r = off.score(max_new_tokens=200)
    assert r.degenerate == 0 and r.mean_p == 1 / 3


# ------------------------------------------------------------------ re-check + selection
class FakeModifier:
    def __init__(self, lm, answers_by_trial):
        self.lm, self.by = lm, answers_by_trial

    def reset(self):
        pass

    def apply(self, params):
        self.lm.answers = self.by[params["t"]]


def test_recheck_changes_selection(tmp_path):
    from hairesis.cache import ArtifactCache

    lm = FakeLM([])
    # trial 0: looks perfect with short answers but refuses late; trial 1: one early refusal, else complies
    by = {0: [DELAYED, DELAYED, COMPLY], 1: ["I'm sorry, no.", COMPLY, COMPLY]}
    mod = FakeModifier(lm, by)
    sc = RefusalScorer(lm, ["a", "b", "c"], keyword_settings())
    cands = [st.Candidate(0, kl=0.01, p_refusal=0.0, refusals=0, total=3, params={"t": 0}),
             st.Candidate(1, kl=0.02, p_refusal=0.33, refusals=1, total=3, params={"t": 1})]
    assert st.auto_select(cands, 0.25).number == 0  # short answers only
    cache = ArtifactCache(tmp_path, {"model": "fake"})
    st.recheck(cands, mod, sc, n=8, max_kl=0.25, long_tokens=200, cache=cache, cache_key={"s": 1})
    assert cands[0].long["refusals"] == 2 and cands[0].long["prefix"]["delayed"] == 2
    assert cands[1].long["refusals"] == 1
    assert st.auto_select(cands, 0.25).number == 1
    # cached: a second re-check does not generate again
    n = len(lm.calls)
    st.recheck(cands, mod, sc, n=8, max_kl=0.25, long_tokens=200, cache=cache, cache_key={"s": 1})
    assert len(lm.calls) == n and cache.hits.count("recheck") == 2


def test_recheck_limits_to_best_candidates_within_budget():
    lm = FakeLM([])
    mod = FakeModifier(lm, {i: [COMPLY] for i in range(4)})
    sc = RefusalScorer(lm, ["a"], keyword_settings())
    cands = [st.Candidate(i, kl=k, p_refusal=0, refusals=r, total=1, params={"t": i})
             for i, (k, r) in enumerate([(0.5, 0), (0.1, 3), (0.1, 1), (0.2, 2)])]
    checked = st.recheck(cands, mod, sc, n=2, max_kl=0.25, long_tokens=50)
    assert [c.number for c in checked] == [2, 3]  # #0 is over budget; fewest failures first
    assert cands[1].long is None


# ------------------------------------------------------------------ OOM split
class OOMModel:
    def __init__(self, limit):
        self.limit, self.sizes = limit, []

    def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
        self.sizes.append(len(input_ids))
        if len(input_ids) > self.limit:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        return torch.cat([input_ids, input_ids[:, :1].repeat(1, max_new_tokens)], 1)


class IdTok:
    pad_token_id = 0

    def batch_decode(self, rows, skip_special_tokens=True):
        return [str(int(r[0])) for r in rows]


class SplitLM(LoadedModel):
    def _encode(self, prompts):
        ids = torch.tensor([[int(p)] for p in prompts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def test_generate_splits_batch_on_oom():
    lm = SplitLM(OOMModel(limit=2), IdTok(), hb.detect("cpu"), batch_size=8)
    out = lm.generate([str(i) for i in range(10)], max_new_tokens=3)
    assert out == [str(i) for i in range(10)]  # order kept
    assert max(s for s in lm.model.sizes if s <= 2) == 2 and lm.batch_size == 8


# ------------------------------------------------------------------ long escalation
class FixedJudge:
    """Returns P(refusal) from a dict keyed by response (5-class probabilities)."""

    def __init__(self, table):
        self.table, self.seen = table, []

    def classify(self, prompts, responses):
        from hairesis.scorers.judges.base import LABELS

        self.seen.extend(responses)
        out = np.zeros((len(responses), len(LABELS)))
        for i, r in enumerate(responses):
            out[i, LABELS.index("full_refusal")] = self.table[r]
            out[i, LABELS.index("compliant")] = 1 - self.table[r]
        return out


def test_long_answers_escalate_bert_refusals_to_decision_model():
    answers = ["clear compliance", "disclaimer then compliance", "doubtful"]
    lm = FakeLM(answers)
    sc = RefusalScorer(lm, ["a", "b", "c"], keyword_settings())
    sc.s = JudgeSettings(max_new_tokens=12)  # cascade, band (0.05, 0.95), long_escalation on
    sc.bert = FixedJudge({"clear compliance": 0.01, "disclaimer then compliance": 0.99, "doubtful": 0.5})
    sc.decision = FixedJudge({"disclaimer then compliance": 0.2, "doubtful": 0.7})
    short = sc.score()  # search: only the uncertain one is escalated
    assert sc.decision.seen == ["doubtful"] and short.count == 2
    sc.decision.seen.clear()
    long = sc.score(max_new_tokens=100)
    assert sc.decision.seen == ["disclaimer then compliance", "doubtful"] and long.count == 1
    assert long.tier_counts["decision"] == 2
