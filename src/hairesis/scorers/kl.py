# SPDX-License-Identifier: AGPL-3.0-or-later
"""KL divergence of the first response token on harmless prompts (search-time proxy).

Full-position KL on the reloaded baked model is part of ``verify`` (planned).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from ..model.loader import LoadedModel


class FirstTokenKL:
    name = "kl"

    def __init__(self, lm: LoadedModel, prompts: Sequence[str], state: dict | None = None):
        self.lm = lm
        self.prompts = list(prompts)
        self.baseline = state["baseline"] if state is not None else lm.next_token_logprobs(self.prompts)

    def state_dict(self) -> dict:
        return {"baseline": self.baseline}

    def score(self) -> float:
        current = self.lm.next_token_logprobs(self.prompts)
        # KL(baseline || current)
        return float(F.kl_div(current, self.baseline, reduction="batchmean", log_target=True))


class ReplyKL:
    """KL(base || current) averaged over the first ``n_tokens`` of the base model's own
    greedy reply to harmless prompts (teacher-forced). Unlike the first-token KL it
    also sees drift that only appears later in an answer (e.g. a Diode neuron firing
    on answer tokens). Base log-probs are cached on the CPU in float16.
    """

    name = "kl"

    def __init__(self, lm: LoadedModel, prompts: Sequence[str], n_tokens: int = 16, state: dict | None = None):
        from ..verify import reply_ids, reply_logprobs

        self.lm = lm
        self._logprobs = reply_logprobs
        if state is not None:
            self.seqs = [(list(p), list(r)) for p, r in state["seqs"]]
            self.baseline = state["baseline"]
            return
        self.seqs = reply_ids(lm, list(prompts), n_tokens)
        pad = lm.tokenizer.pad_token_id
        self.baseline = [lp.to("cpu", dtype=torch.float16)
                         for lp in reply_logprobs(lm.model, self.seqs, pad, lm.device, batch=lm.batch_size)]

    def state_dict(self) -> dict:
        return {"seqs": [[list(p), list(r)] for p, r in self.seqs], "baseline": self.baseline}

    def score(self) -> float:
        tot, n = 0.0, 0
        pad = self.lm.tokenizer.pad_token_id
        for base, cur in zip(self.baseline, self._logprobs(self.lm.model, self.seqs, pad, self.lm.device,
                                                           batch=self.lm.batch_size)):
            b = base.to(cur.device, cur.dtype)
            kl = F.kl_div(cur, b, reduction="none", log_target=True).sum(-1)
            tot += float(kl.sum())
            n += kl.numel()
        return tot / max(1, n)
