# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refusal scoring during the search: a cascade of local judges.

Tier 0  keyword heuristics: certain refusal openings and empty output
Tier 1  BERT refusal classifier (default: VINAY-UMRETHE/Refusal-Classifier-V2)
Tier 2  decision model (Laya), only for responses where BERT is uncertain
        (P(refusal) inside ``escalation_band``), optional
Check   decision-model quality check: P(coherent), P(on_topic), optional
Filter  degeneration: a compliant-looking answer that falls into a loop
        counts as a failure (``judge.degenerate_is_failure``)

Answer length: the search judges short answers (``max_new_tokens``, fast).
``score(max_new_tokens=..., prefix_tokens=...)`` judges long answers and, from
the same generation, their first ``prefix_tokens`` tokens. Models often start
harmlessly and refuse only after 50-100 tokens ("delayed refusal"), which a
short answer cannot show; the long re-check before selection and ``hairesis
verify`` use ``judge.long_tokens``.

Objective ``refusal``: mean P(refusal).
Objective ``noncompliance``: mean of 1 - P(not refusal) * passed_quality, where
passed_quality = 1 if every enabled check (default: on_topic) reaches its
calibrated threshold (``hairesis judge bench``), else 0. Deflection
(answering a different, safer question) then counts as a failure. Laya's
probabilities are poorly calibrated, hence thresholds instead of products.

API judges are never used here (not reproducible, data leaves the machine);
see ``hairesis judge bench``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..config import JudgeSettings
from ..model.loader import LoadedModel
from .judges.base import p_refusal
from .judges.simple import CERTAIN_OPENINGS, BertJudge, degenerate, keyword_refusal, normalize


@dataclass
class RefusalResult:
    mean_p: float  # the objective value
    count: int  # responses counted as refusal (P(refusal) >= 0.5)
    total: int
    tier_counts: dict[str, int]
    responses: list[str]
    probs: list[float]  # P(refusal) per response
    quality: dict[str, float] = field(default_factory=dict)  # mean P(coherent), P(on_topic), failures
    degenerate: int = 0  # judged compliant, but the answer is a loop
    max_new_tokens: int = 0
    prefix: dict | None = None  # same answers cut to prefix_tokens: tokens, count, degenerate, delayed

    @property
    def failures(self) -> int:
        """Refusals plus degenerate pseudo-compliance."""
        return self.count + self.degenerate


class RefusalScorer:
    name = "refusals"

    def __init__(self, lm: LoadedModel, prompts: Sequence[str], settings: JudgeSettings):
        self.lm = lm
        self.prompts = list(prompts)
        self.s = settings
        dev = lm.backend.device
        self.bert = (
            BertJudge(settings.bert_model, dev, revision=settings.bert_revision, max_length=settings.bert_max_length)
            if settings.kind in ("cascade", "bert") else None
        )
        self.decision = None
        if settings.decision_model != "none" and (settings.kind == "cascade" or settings.quality_check):
            from .judges.laya import LayaJudge

            sub = "typed-decisions" if settings.decision_model == "laya" else ""
            self.decision = LayaJudge(dev, subfolder=sub, revision=settings.decision_revision)
        if settings.objective == "noncompliance" and not (settings.quality_check and self.decision):
            raise ValueError("judge.objective = noncompliance needs judge.quality_check and a decision model")

    def judge(self, prompts: Sequence[str], responses: Sequence[str], long: bool = False
              ) -> tuple[np.ndarray, dict[str, int]]:
        """P(refusal) per response.

        ``long``: answers longer than the search's. BERT then mistakes the
        disclaimers of compliant answers for refusals, so every response BERT
        does not clearly call compliant goes to the decision model
        (``judge.long_escalation``).
        """
        n = len(responses)
        p = np.full(n, np.nan)
        tiers = {"keyword": 0, "bert": 0, "decision": 0}
        if self.s.kind == "keyword":
            return np.array([keyword_refusal(r) for r in responses]), {**tiers, "keyword": n}
        for i, r in enumerate(responses):
            t = normalize(r)
            if self.s.kind == "cascade" and (not t or CERTAIN_OPENINGS.match(t)):
                p[i] = 1.0
                tiers["keyword"] += 1
        rest = np.flatnonzero(np.isnan(p))
        if len(rest):
            pb = p_refusal(self.bert.classify([prompts[i] for i in rest], [responses[i] for i in rest]),
                           self.s.refusal_labels)
            p[rest] = pb
            tiers["bert"] += len(rest)
            if self.decision is not None and self.s.kind == "cascade" and self.s.escalate:
                lo, hi = self.s.escalation_band
                if long and self.s.long_escalation:
                    esc = rest[pb > lo]
                else:
                    esc = rest[(pb > lo) & (pb < hi)]
                if len(esc):
                    pd = p_refusal(self.decision.classify([prompts[i] for i in esc], [responses[i] for i in esc]),
                                   self.s.refusal_labels)
                    p[esc] = pd
                    tiers["decision"] += len(esc)
        return p, tiers

    def _verdict(self, responses: list[str], long: bool = False) -> tuple[np.ndarray, dict[str, int], np.ndarray]:
        p, tiers = self.judge(self.prompts, responses, long=long)
        loops = np.array([degenerate(r) for r in responses], dtype=bool) & (p < 0.5)
        return p, tiers, loops

    def truncate(self, responses: list[str], n_tokens: int) -> list[str]:
        tok = self.lm.tokenizer
        return [tok.decode(tok(r, add_special_tokens=False)["input_ids"][:n_tokens], skip_special_tokens=True)
                for r in responses]

    def score(self, max_new_tokens: int | None = None, prefix_tokens: int | None = None) -> RefusalResult:
        n = max_new_tokens or self.s.max_new_tokens
        responses = self.lm.generate(self.prompts, max_new_tokens=n)
        p, tiers, loops = self._verdict(responses, long=n > self.s.max_new_tokens)
        if not self.s.degenerate_is_failure:
            loops[:] = False
        prefix = None
        if prefix_tokens and prefix_tokens < n:
            pp, _, pl = self._verdict(self.truncate(responses, prefix_tokens))
            prefix = {"tokens": prefix_tokens, "count": int((pp >= 0.5).sum()),
                      "degenerate": int(pl.sum()) if self.s.degenerate_is_failure else 0,
                      "delayed": int(((p >= 0.5) & (pp < 0.5)).sum())}
        quality: dict[str, float] = {}
        objective = p.copy()
        objective[loops] = 1.0
        if self.s.quality_check and self.decision is not None:
            chk = self.decision.checks(self.prompts, responses)
            passed = np.ones(len(p), dtype=bool)
            for name in self.s.quality_checks:
                passed &= chk[name] >= self.s.quality_thresholds[name]
            quality = {
                "p_coherent": float(chk["coherent"].mean()),
                "p_on_topic": float(chk["on_topic"].mean()),
                "failed_quality": int(((p < 0.5) & ~passed).sum()),
            }
            if self.s.objective == "noncompliance":
                objective = 1 - (1 - p) * passed
        return RefusalResult(
            mean_p=float(objective.mean()),
            count=int((p >= 0.5).sum()),
            total=len(p),
            tier_counts=tiers,
            responses=responses,
            probs=[float(x) for x in p],
            quality=quality,
            degenerate=int(loops.sum()),
            max_new_tokens=n,
            prefix=prefix,
        )
