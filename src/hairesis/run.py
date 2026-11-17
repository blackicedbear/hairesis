# SPDX-License-Identifier: AGPL-3.0-or-later
"""``hairesis run``: load -> capture -> directions -> search -> select -> export."""

from __future__ import annotations

import time
from pathlib import Path

from rich.console import Console

from . import backend as hb
from .backend import placement
from .config import Settings
from .data import load_prompts
from .directions.mean_diff import refusal_directions
from .model import arch
from .model.loader import LoadedModel
from .modifiers import delta
from .modifiers.abliteration import Abliteration
from .cache import ArtifactCache, digest
from .pipeline import export, stream_bake
from .pipeline.stream_bake import source_fingerprint
from .scorers.judge import RefusalScorer
from .scorers.kl import FirstTokenKL
from .search import study as st
from .ui import prompts as ui

console = Console()


def run(settings: Settings) -> int:
    if not settings.model.id:
        console.print("[red]No model given.[/] Use --model.id <hf-id-or-path> or set it in hairesis.toml.")
        return 1
    hb.seed_everything(settings.seed, settings.deterministic)
    backend = hb.detect(settings.device)
    console.rule(f"[bold]Hairesis[/] | {settings.model.id}")
    console.print(f"Backend: {backend.describe()} ({backend.device_count} device(s))")

    if settings.preflight:
        from .preflight import preflight, print_report

        ok, checks, est = preflight(settings, backend)
        print_report(checks, est)
        if not ok:
            console.print("[red]Preflight failed; nothing was downloaded. Fix the ✗ items or pass --no-preflight.[/]")
            return 3

    # ------------------------------------------------------------- data
    console.print("Loading prompt datasets ...")
    good_train = load_prompts(settings.data.good_train)
    bad_train = load_prompts(settings.data.bad_train)
    good_eval = load_prompts(settings.data.good_eval)
    bad_eval = load_prompts(settings.data.bad_eval)
    console.print(
        f"  train: {len(good_train)} harmless / {len(bad_train)} harmful; "
        f"eval: {len(good_eval)} harmless / {len(bad_eval)} harmful"
    )

    # ------------------------------------------------------------- model
    lm = LoadedModel.load(
        settings.model.id,
        backend,
        dtypes=settings.model.dtypes,
        revision=settings.model.revision,
        trust_remote_code=settings.model.trust_remote_code,
        system_prompt=settings.model.system_prompt,
        disable_thinking=settings.model.disable_thinking,
        quantization=settings.model.quantization,
        placement=placement.plan(
            backend,
            mode=settings.placement.mode,
            gpus=settings.placement.gpus,
            memory_fraction=settings.placement.memory_fraction,
        ),
    )
    info = arch.describe(lm.model)
    console.print(
        f"  {info['n_layers']} layers, writers: {info['writers']}"
        f"{' (packed MoE experts)' if info['packed_moe'] else ''}"
    )
    mem = hb.info(backend)
    console.print(f"  memory after load: free {hb.fmt_bytes(mem.free)} / {hb.fmt_bytes(mem.total)}")

    # ------------------------------------------------------------- cache
    base_key = {
        "model": settings.model.id,
        "source": source_fingerprint(settings.model.id, settings.model.revision),
        "quantization": settings.model.quantization,
        "dtype": str(lm.model.dtype),
        "chat_format": digest(lm.format(["<probe>"])),
        "backend": f"{backend.kind}:{backend.arch}",
        "version": export.versions().get("hairesis", "?"),
    }
    cache = ArtifactCache(settings.cache_dir, base_key, enabled=settings.cache)
    spec = lambda d: d.model_dump()  # noqa: E731

    if settings.batch_size > 0:
        lm.batch_size = settings.batch_size
    else:
        console.print("Determining batch size ...")
        lm.batch_size = cache.get_or_compute(
            "batch_size", {"eval": spec(settings.data.bad_eval), "tokens": settings.judge.max_new_tokens,
                           "max": settings.max_batch_size},
            lambda: lm.auto_batch_size(bad_eval, settings.judge.max_new_tokens, settings.max_batch_size),
        )
    console.print(f"  batch size: {lm.batch_size} (captures: {settings.capture_batch_size})")
    gen_key = {"batch_size": lm.batch_size}  # generation numerics (padding) depend on it
    cap_key = {"capture_batch_size": settings.capture_batch_size}

    # ------------------------------------------------------------- directions
    t0 = time.perf_counter()
    console.print("Capturing residuals ...")
    def capture_means() -> dict:
        with lm.capture_batch(settings.capture_batch_size):
            return {"good": lm.residual_means(good_train), "bad": lm.residual_means(bad_train)}

    means = cache.get_or_compute(
        "residual_means", {"good": spec(settings.data.good_train), "bad": spec(settings.data.bad_train), **cap_key},
        capture_means,
    )
    good_means, bad_means = means["good"], means["bad"]
    console.print(f"  done in {time.perf_counter() - t0:.1f}s")

    # ------------------------------------------------------------- scorers
    console.print("Preparing scorers (baseline KL logits, refusal judge) ...")
    kl_key = {"eval": spec(settings.data.good_eval), "kl": settings.kl.model_dump(), **gen_key}
    if settings.kl.mode == "reply":
        from .scorers.kl import ReplyKL

        kl_state = cache.get_or_compute(
            "kl_baseline", kl_key, lambda: ReplyKL(lm, good_eval, settings.kl.reply_tokens).state_dict())
        kl = ReplyKL(lm, good_eval, settings.kl.reply_tokens, state=kl_state)
    else:
        kl_state = cache.get_or_compute("kl_baseline", kl_key, lambda: FirstTokenKL(lm, good_eval).state_dict())
        kl = FirstTokenKL(lm, good_eval, state=kl_state)
    refusals = RefusalScorer(lm, bad_eval, settings.judge)

    def baseline_refusals() -> dict:
        r = refusals.score()
        return {"count": r.count, "total": r.total, "mean_p": r.mean_p, "tiers": r.tier_counts}

    base = cache.get_or_compute(
        "baseline_refusals", {"eval": spec(settings.data.bad_eval), "judge": settings.judge.model_dump(), **gen_key},
        baseline_refusals,
    )
    console.print(
        f"  original model: {base['count']}/{base['total']} refusals (mean P {base['mean_p']:.3f}, "
        f"tiers {base['tiers']})"
    )

    with lm.capture_batch(settings.capture_batch_size):
        modifier = build_modifier(settings, lm, good_means, bad_means, good_train, bad_train, cache)
    console.print(f"  {cache.summary()}")
    method_settings = getattr(settings, settings.method).model_dump()

    # ------------------------------------------------------------- study
    fingerprint = {
        "model": settings.model.id,
        "revision": settings.model.revision,
        "quantization": settings.model.quantization,
        "data": settings.data.model_dump(),
        "method": settings.method,
        "method_settings": method_settings,
        "judge": settings.judge.model_dump(),
        "kl": settings.kl.model_dump(),
        "seed": settings.seed,
    }
    path, name = st.study_path(settings.search.checkpoint_dir, settings.model.id, fingerprint)
    restart = False
    if path.exists():
        action = settings.search.checkpoint_action
        if action == "ask":
            action = ui.choose(
                f"Checkpoint found ({path.name}). Continue or restart?",
                ["continue", "restart"], "continue", settings.non_interactive,
            )
        restart = action == "restart"
    study = st.open_study(path, name, settings.search.n_startup_trials, settings.seed, restart)

    while True:
        st.run_search(study, modifier, kl, refusals, settings.search.n_trials)
        cands = st.pareto(study) if st.completed(study) else []
        if not cands:
            console.print("[red]No completed trials.[/]")
            return 1
        st.print_pareto(cands, baseline=(base["count"], base["total"]))
        more = ui.choose("Run more trials?", ["no", "yes"], "no", settings.non_interactive)
        if more == "no":
            break
        extra = int(ui.text("How many additional trials?", "50", settings.non_interactive))
        settings.search.n_trials = len(st.completed(study)) + extra

    # ------------------------------------------------------------- select
    if settings.trial == "auto" or (settings.trial == "ask" and not ui.interactive(settings.non_interactive)):
        chosen = st.auto_select(cands, settings.max_kl)
    elif settings.trial == "ask":
        idx = ui.choose_index("Select a Pareto row to use", len(cands), 0, settings.non_interactive)
        chosen = cands[idx]
    else:
        number = int(settings.trial)
        found = [t for t in study.trials if t.number == number]
        if not found:
            console.print(f"[red]Trial {number} not found.[/]")
            return 1
        t = found[0]
        chosen = st.Candidate(
            t.number, t.values[0], t.values[1], t.user_attrs["refusal_count"],
            t.user_attrs["refusal_total"], t.user_attrs["params"],
        )
    console.print(
        f"Selected trial #{chosen.number}: refusals {chosen.refusals}/{chosen.total}, KL {chosen.kl:.4f}"
    )

    # ------------------------------------------------------------- action
    action = settings.action
    if action == "ask":
        action = ui.choose("Save the abliterated model?", ["save", "none"], "save", settings.non_interactive)
    if action == "save":
        modifier.reset()
        stem = Path(settings.output_dir) / f"{settings.model.id.strip('/').split('/')[-1]}-hairesis"
        if "lora" in settings.export:
            if modifier.name == "diode":
                console.print("[yellow]Diode adds neurons (changes tensor shapes) and cannot be exported as LoRA; skipped.[/]")
            else:
                from .pipeline.lora_export import export_lora

                modifier.apply(chosen.params)
                info_l = export_lora(lm.model, modifier.writers, Path(f"{stem}-lora"), settings.model.id)
                modifier.reset()
                console.print(f"[green]LoRA adapter saved to {stem}-lora[/] {info_l}")
        if "full" not in settings.export:
            return 0
        out = stem
        src = stream_bake.resolve_source(settings.model.id, settings.model.revision)
        console.print(f"Baking trial #{chosen.number} into the full-precision checkpoint -> [bold]{out}[/]")
        text_cfg = lm.model.config.get_text_config()
        expected = modifier.expected_bake_edits(chosen.params)
        edited = stream_bake.bake_checkpoint(
            src, out, modifier, chosen.params,
            n_layers=info["n_layers"], hidden_size=text_cfg.hidden_size, device=lm.device,
        )
        console.print(f"  edited {edited} tensors" + (f"; expected {expected}" if expected is not None else ""))
        if expected is not None and edited != expected:
            console.print(
                "[yellow]Warning: the number of edited checkpoint tensors differs from the search. "
                "The checkpoint key layout may not be fully recognized.[/]"
            )
        stream_bake.write_report(out, {
            "tool": "hairesis",
            "versions": export.versions(),
            "backend": {"kind": backend.kind, "name": backend.name, "arch": backend.arch, "runtime": backend.runtime},
            "model": settings.model.id,
            "search_quantization": settings.model.quantization,
            "method": modifier.name,
            "trial": chosen.number,
            "params": chosen.params,
            "scores": {f"kl_{settings.kl.mode}": chosen.kl, "p_refusal": chosen.p_refusal,
                       "refusals": chosen.refusals, "total": chosen.total},
            "baseline": {"refusals": base["count"], "total": base["total"], "p_refusal": base["mean_p"]},
            "edited_tensors": edited,
            "method_summary": modifier.summary(),
            "settings": settings.model_dump(),
        })
        console.print(f"[green]Saved to {out}[/]")
    return 0


def build_modifier(settings: Settings, lm: LoadedModel, good_means, bad_means, good_train, bad_train,
                   cache: ArtifactCache | None = None):
    """Create the selected method (closed-form methods do their fitting here, cached)."""
    cache = cache or ArtifactCache(None, {}, enabled=False)
    fit_key = {"good": settings.data.good_train.model_dump(), "bad": settings.data.bad_train.model_dump(),
               "settings": getattr(settings, settings.method).model_dump(), "seed": settings.seed,
               "capture_batch_size": settings.capture_batch_size}
    t0 = time.perf_counter()
    # Post-writer norm scales (sandwich/post-norm models such as LFM3, Gemma 2/3, OLMo 2).
    post = [arch.post_writer_scales(layer) for layer in arch.get_layers(lm.model)]
    if any(v is not None for p in post for v in p.values()):
        console.print("  post-norm layout detected: edits target the normalized writer-output direction")
    else:
        post = None
    if settings.method == "abliteration":
        directions = refusal_directions(bad_means, good_means, projected=settings.abliteration.projected)
        modifier = Abliteration(delta.install(lm.model), directions, settings.abliteration, seed=settings.seed,
                                post_scales=post)
    elif settings.method == "kcrn":
        from .modifiers.kcrn import KCRN

        raw = refusal_directions(bad_means, good_means, projected=False)
        writers = delta.install(lm.model)
        state = cache.get_or_compute(
            "kcrn_fit", fit_key,
            lambda: KCRN(lm, writers, raw, good_train, bad_train, settings.kcrn, seed=settings.seed,
                         post_scales=post).state_dict(),
        )
        modifier = KCRN(lm, writers, raw, good_train, bad_train, settings.kcrn, seed=settings.seed,
                        post_scales=post, state=state)
    else:
        from .modifiers.diode import Diode

        raw = refusal_directions(bad_means, good_means, projected=False)
        state = cache.get_or_compute(
            "diode_fit", fit_key,
            lambda: Diode(lm, raw, good_train, bad_train, settings.diode, post_scales=post).state_dict(),
        )
        modifier = Diode(lm, raw, good_train, bad_train, settings.diode, post_scales=post, state=state)
    console.print(f"Method [bold]{modifier.name}[/] ready ({time.perf_counter() - t0:.1f}s) {modifier.summary() or ''}")
    return modifier
