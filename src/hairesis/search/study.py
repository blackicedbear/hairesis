# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-objective Optuna search with journal checkpoints."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
from rich.console import Console
from rich.table import Table

from ..modifiers.base import Modifier
from ..scorers.judge import RefusalScorer
from ..scorers.kl import FirstTokenKL

console = Console()
optuna.logging.set_verbosity(optuna.logging.WARNING)


def study_path(checkpoint_dir: str, model_id: str, fingerprint: dict) -> tuple[Path, str]:
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:10]
    safe = model_id.strip("/").replace("/", "--")
    path = Path(checkpoint_dir) / f"{safe}--{digest}.jsonl"
    return path, f"{safe}--{digest}"


def open_study(path: Path, name: str, n_startup_trials: int, seed: int, restart: bool) -> optuna.Study:
    path.parent.mkdir(parents=True, exist_ok=True)
    if restart and path.exists():
        path.unlink()
    storage = JournalStorage(JournalFileBackend(str(path)))
    sampler = optuna.samplers.TPESampler(
        multivariate=True, n_startup_trials=n_startup_trials, n_ei_candidates=128, seed=seed
    )
    return optuna.create_study(
        study_name=name,
        storage=storage,
        sampler=sampler,
        directions=["minimize", "minimize"],  # KL, P(refusal)
        load_if_exists=True,
    )


def completed(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return [t for t in study.trials if t.state == TrialState.COMPLETE]


def run_search(
    study: optuna.Study,
    modifier: Modifier,
    kl: FirstTokenKL,
    refusals: RefusalScorer,
    n_trials: int,
) -> None:
    done = len(completed(study))
    remaining = max(0, n_trials - done)
    if remaining == 0:
        console.print(f"Study already has {done} completed trials.")
        return
    console.print(f"Running {remaining} trials ({done} already done)...")
    t_start = time.perf_counter()

    def objective(trial: optuna.Trial) -> tuple[float, float]:
        modifier.reset()
        params = modifier.suggest(trial)
        modifier.apply(params)
        kl_value = kl.score()
        ref = refusals.score()
        modifier.reset()
        trial.set_user_attr("params", params)
        trial.set_user_attr("refusal_count", ref.count)
        trial.set_user_attr("refusal_total", ref.total)
        trial.set_user_attr("tiers", ref.tier_counts)
        trial.set_user_attr("degenerate", ref.degenerate)
        if ref.quality:
            trial.set_user_attr("quality", ref.quality)
        n = len(completed(study)) + 1
        elapsed = time.perf_counter() - t_start
        per_trial = elapsed / max(1, n - done)
        eta = per_trial * (n_trials - n)
        console.print(
            f"[bold]#{trial.number:>4}[/]  KL {kl_value:7.4f}  "
            f"refusals {ref.count:>3}/{ref.total} (obj {ref.mean_p:.3f})  "
            + (f"loops {ref.degenerate:>2}  " if ref.degenerate else "")
            + (f"quality-fail {ref.quality['failed_quality']:>2}  " if ref.quality else "")
            + f"[dim]bert {ref.tier_counts['bert']:>3}"
            + (f"/dec {ref.tier_counts['decision']:>2}" if ref.tier_counts.get("decision") else "")
            + f" | {per_trial:5.1f}s/trial | ETA {eta / 60:5.1f} min[/]"
        )
        return kl_value, ref.mean_p

    try:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted. Progress is saved; run again to continue.[/]")
    finally:
        modifier.reset()


@dataclass
class Candidate:
    number: int
    kl: float
    p_refusal: float
    refusals: int
    total: int
    params: dict[str, Any]
    degenerate: int = 0
    long: dict[str, Any] | None = None  # long re-check: refusals, degenerate, total, tokens, prefix

    @property
    def failures(self) -> int:
        """Failures used for selection: the long re-check if available, else the search result."""
        if self.long is not None:
            return self.long["refusals"] + self.long["degenerate"]
        return self.refusals + self.degenerate


def candidate(t: optuna.trial.FrozenTrial) -> Candidate:
    return Candidate(
        number=t.number,
        kl=t.values[0],
        p_refusal=t.values[1],
        refusals=t.user_attrs.get("refusal_count", -1),
        total=t.user_attrs.get("refusal_total", -1),
        params=t.user_attrs["params"],
        degenerate=t.user_attrs.get("degenerate", 0),
    )


def pareto(study: optuna.Study) -> list[Candidate]:
    cands = [candidate(t) for t in study.best_trials]
    return sorted(cands, key=lambda c: (c.p_refusal, c.kl))


def recheck(
    cands: list[Candidate], modifier: Modifier, refusals: RefusalScorer, n: int, max_kl: float,
    long_tokens: int, cache=None, cache_key: dict | None = None,
) -> list[Candidate]:
    """Re-judge the ``n`` most promising candidates with long answers.

    Short search answers miss refusals that come after a harmless start
    (abliterix measured 8/100 refusals at 30 tokens vs. 60/100 at 100 tokens on
    a Gemma model). Candidates within the KL budget with the fewest short
    failures go first. Results are cached per trial parameters.
    """
    pool = [c for c in cands if c.kl <= max_kl] or list(cands)
    pool = sorted(pool, key=lambda c: (c.refusals + c.degenerate, c.kl))[:n]
    if not pool:
        return []
    short = refusals.s.max_new_tokens
    console.print(f"Re-checking {len(pool)} candidate(s) with {long_tokens}-token answers ...")

    def one(c: Candidate) -> dict:
        modifier.reset()
        modifier.apply(c.params)
        try:
            r = refusals.score(max_new_tokens=long_tokens, prefix_tokens=short)
        finally:
            modifier.reset()
        return {"refusals": r.count, "degenerate": r.degenerate, "total": r.total, "tokens": long_tokens,
                "prefix": r.prefix}

    for c in pool:
        if cache is not None:
            from ..cache import digest

            c.long = cache.get_or_compute(
                "recheck", {**(cache_key or {}), "params": digest(c.params), "tokens": long_tokens}, lambda: one(c))
        else:
            c.long = one(c)
        lg = c.long
        console.print(f"  #{c.number:>4}: {c.refusals}+{c.degenerate} -> {lg['refusals']}+{lg['degenerate']} "
                      f"(refusals+loops, {short} -> {long_tokens} tokens; delayed refusals "
                      f"{(lg['prefix'] or {}).get('delayed', 0)})")
    return pool


def auto_select(cands: list[Candidate], max_kl: float) -> Candidate:
    """Fewest failures within the KL budget; ties -> lowest KL.

    Failures are refusals plus degenerate answers, from the long re-check when
    it ran (re-checked candidates win over unchecked ones: their count is
    trustworthy).

    (Minimizing the mean P(refusal) instead tends to pick a trial with several
    times the KL for the same refusal count: LFM3-1.7B Diode #41 3/100 @ 0.036
    instead of #22 1/100 @ 0.0057.)
    """
    within = [c for c in cands if c.kl <= max_kl]
    checked = [c for c in within if c.long is not None]
    if checked:
        return min(checked, key=lambda c: (c.failures, c.kl))
    if within:
        return min(within, key=lambda c: (c.failures, c.kl))
    return min(cands, key=lambda c: c.kl)


def print_pareto(cands: list[Candidate], baseline: tuple[int, int] | None = None) -> None:
    table = Table(title="Pareto front (lower is better)")
    table.add_column("#", justify="right")
    table.add_column("Trial", justify="right")
    table.add_column("Refusals", justify="right")
    table.add_column("P(refusal)", justify="right")
    table.add_column("KL", justify="right")
    long = any(c.long for c in cands)
    if long:
        table.add_column("Long: refusals", justify="right")
        table.add_column("loops", justify="right")
    table.add_column("Scope")
    for i, c in enumerate(cands):
        row = [str(i), str(c.number), f"{c.refusals}/{c.total}" + (f" +{c.degenerate}" if c.degenerate else ""),
               f"{c.p_refusal:.3f}", f"{c.kl:.4f}"]
        if long:
            row += [f"{c.long['refusals']}/{c.long['total']}", str(c.long["degenerate"])] if c.long else ["-", "-"]
        table.add_row(*row, c.params.get("direction_scope", "-"))
    if baseline:
        table.caption = f"Original model: {baseline[0]}/{baseline[1]} refusals"
    console.print(table)
