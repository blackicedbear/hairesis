# SPDX-License-Identifier: AGPL-3.0-or-later
"""KL divergence of the first response token on harmless prompts (search-time proxy).

Full-position KL on the reloaded baked model is part of ``verify`` (planned).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn.functional as F

from ..model.loader import LoadedModel


class FirstTokenKL:
    name = "kl"

    def __init__(self, lm: LoadedModel, prompts: Sequence[str]):
        self.lm = lm
        self.prompts = list(prompts)
        self.baseline = lm.next_token_logprobs(self.prompts)

    def score(self) -> float:
        current = self.lm.next_token_logprobs(self.prompts)
        # KL(baseline || current)
        return float(F.kl_div(current, self.baseline, reduction="batchmean", log_target=True))
