# SPDX-License-Identifier: AGPL-3.0-or-later
"""What happens after the search (heretic-style menus).

Trial menu: the Pareto trials, "Run additional trials", "Exit".
Action menu for the chosen trial (applied to the loaded model):

* Save the model to a local folder (asked, with a suggested default)
* Upload the model to Hugging Face (token from the HF login / HF_TOKEN, or asked
  and never stored; repository name; public/private)
* Chat with the model (the trial is applied at runtime, so this is exactly the
  model that would be saved)
* Return to the trial selection

Every action is wrapped in an error handler so a failure (full disk, network,
wrong token, ...) never loses the search; another action can be tried.

Non-interactive runs use --trial, --action, --save-directory, --export-strategy,
--upload-repo-id and --upload-private instead of the menus.
"""

from __future__ import annotations

import shutil
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console

from . import backend as hb
from .config import Settings
from .model.loader import LoadedModel
from .modifiers.base import Modifier
from .pipeline import export, stream_bake
from .search.study import Candidate, auto_select, print_pareto

console = Console()

SAVE, UPLOAD, CHAT, BACK = "save", "upload", "chat", ""


@dataclass
class Session:
    """Everything the actions need from the run."""

    settings: Settings
    lm: LoadedModel
    modifier: Modifier
    backend: Any
    n_layers: int
    baseline: dict  # search-length refusals of the original model
    baseline_long: dict | None = None
    applied: Candidate | None = field(default=None, repr=False)

    @property
    def model_name(self) -> str:
        return self.settings.model.id.strip("/").split("/")[-1]

    @property
    def default_directory(self) -> Path:
        return Path(self.settings.output_dir) / f"{self.model_name}-hairesis"

    @property
    def lora_possible(self) -> bool:
        return self.modifier.name != "diode"

    def apply(self, cand: Candidate) -> None:
        if self.applied is not cand:
            self.modifier.reset()
            self.modifier.apply(cand.params)
            self.applied = cand


def flat_params(params: dict, prefix: str = "") -> list[tuple[str, str]]:
    """Nested trial parameters as (dotted name, formatted value) rows."""
    out: list[tuple[str, str]] = []
    for k, v in params.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out += flat_params(v, name + ".")
        else:
            out.append((name, f"{v:.4g}" if isinstance(v, float) else str(v)))
    return out


# ------------------------------------------------------------------ prompts
def _q():
    import questionary

    return questionary


def _style():
    from questionary import Style

    return Style([("highlighted", "reverse")])


def trial_title(c: Candidate) -> str:
    s = f"[Trial {c.number:>4}] refusals {c.refusals:>3}/{c.total}"
    if c.degenerate:
        s += f" +{c.degenerate} loops"
    if c.long:
        s += f" | {c.long['tokens']}-token answers: {c.long['refusals']}/{c.long['total']}"
        if c.long["degenerate"]:
            s += f" +{c.long['degenerate']} loops"
    return s + f" | KL {c.kl:.4f}"


def choose_trial(cands: list[Candidate], max_kl: float) -> Candidate | str | None:
    """Returns a candidate, "more" (run additional trials) or None (exit)."""
    q = _q()
    best = auto_select(cands, max_kl)
    choices = [q.Choice(title=trial_title(c) + ("   <- suggested" if c is best else ""), value=c) for c in cands]
    choices += [q.Choice(title="Run additional trials", value="more"), q.Choice(title="Exit program", value="exit")]
    console.print()
    console.print("The trials above are Pareto optimal (fewer refusals vs. less change). After selecting one you can "
                  "save the model, upload it to Hugging Face or chat with it, and come back here to pick another.")
    answer = q.select("Which trial do you want to use?", choices=choices, default=choices[cands.index(best)],
                      style=_style()).ask()
    return None if answer in (None, "exit") else answer


def ask_more_trials() -> int:
    q = _q()
    while True:
        answer = q.text("How many additional trials do you want to run?", default="50").ask()
        if not answer:
            return 0
        try:
            n = int(answer)
        except ValueError:
            console.print("[red]Please enter a number.[/]")
            continue
        if n > 0:
            return n
        console.print("[red]Please enter a number greater than 0.[/]")


def ask_strategy(sess: Session) -> str | None:
    s = sess.settings.export_strategy
    if s != "ask":
        return s
    if not sess.lora_possible:
        console.print("[dim]Diode adds neurons (changes tensor shapes), so it can only be saved as a full model.[/]")
        return "full"
    q = _q()
    return q.select(
        "How do you want to export the model?",
        choices=[
            q.Choice("Full model (edited copy of the original checkpoint)", value="full"),
            q.Choice("LoRA adapter only (a few MB; applied to the original model with PEFT/vLLM)", value="lora"),
            q.Choice("Both (adapter in a '-lora' folder next to the model)", value="both"),
        ],
        style=_style(),
    ).ask()


# ------------------------------------------------------------------ directories
def check_directory(sess: Session, directory: Path, interactive: bool) -> bool:
    """A new or empty folder, or a previous Hairesis export (then replaced). Never the source model."""
    directory = directory.expanduser()
    src = stream_bake.resolve_source(sess.settings.model.id, sess.settings.model.revision).resolve()
    target = directory.resolve()
    if target == src or src.is_relative_to(target) or target.is_relative_to(src):
        console.print(f"[red]{directory} is (inside) the original model; choose another folder.[/]")
        return False
    if target.exists() and not target.is_dir():
        console.print(f"[red]{directory} is a file.[/]")
        return False
    if target.exists() and any(target.iterdir()):
        previous = any((target / f).exists() for f in ("hairesis_report.json", "adapter_config.json"))
        if not previous:
            console.print(f"[red]{directory} is not empty and not a Hairesis export; choose a new or empty folder.[/]")
            return False
        if interactive and not _q().confirm(f"{directory} contains a previous Hairesis export. Replace it?",
                                            default=False).ask():
            return False
        shutil.rmtree(target)
        console.print(f"  [dim]removed the previous export in {directory}[/]")
    return True


def ask_directory(sess: Session) -> Path | None:
    if sess.settings.save_directory:
        return Path(sess.settings.save_directory)
    answer = _q().path("Path to the folder:", default=str(sess.default_directory), only_directories=True).ask()
    return Path(answer) if answer else None


# ------------------------------------------------------------------ export
def report(sess: Session, cand: Candidate, strategy: str) -> dict:
    s = sess.settings
    be = sess.backend
    return {
        "tool": "hairesis",
        "versions": export.versions(),
        "backend": {"kind": be.kind, "name": be.name, "arch": be.arch, "runtime": be.runtime},
        "model": s.model.id,
        "revision": s.model.revision,
        "search_quantization": s.model.quantization,
        "method": sess.modifier.name,
        "export": strategy,
        "trial": cand.number,
        "params": cand.params,
        "scores": {f"kl_{s.kl.mode}": cand.kl, "p_refusal": cand.p_refusal, "refusals": cand.refusals,
                   "degenerate": cand.degenerate, "total": cand.total, "answer_tokens": s.judge.max_new_tokens,
                   "long": cand.long},
        "baseline": {"refusals": sess.baseline["count"], "total": sess.baseline["total"],
                     "p_refusal": sess.baseline["mean_p"], "long": sess.baseline_long},
        "method_summary": sess.modifier.summary(),
        "settings": s.model_dump(),
    }


def model_card(sess: Session, cand: Candidate, strategy: str, base_text: str) -> str:
    """README.md: Hairesis intro + table, then the original model card (front matter merged)."""
    import yaml

    s = sess.settings
    meta: dict[str, Any] = {}
    body = base_text
    if base_text.startswith("---"):
        end = base_text.find("\n---", 3)
        if end > 0:
            meta = yaml.safe_load(base_text[3:end]) or {}
            body = base_text[end + 4 :].lstrip("\n")
    tags = list(meta.get("tags") or [])
    for t in ("hairesis", "abliterated"):
        if t not in tags:
            tags.append(t)
    meta["tags"] = tags
    if not Path(s.model.id).exists():  # a Hub id, not a local path
        meta["base_model"] = s.model.id
        if strategy == "lora":
            meta["library_name"] = "peft"
    b, bl = sess.baseline, sess.baseline_long
    rows = [f"| Refusals ({s.judge.max_new_tokens}-token answers, search eval set) | "
            f"{cand.refusals}/{cand.total} | {b['count']}/{b['total']} |"]
    if cand.long:
        orig = f"{bl['refusals']}/{bl['total']}" if bl else "–"
        rows.append(f"| Refusals ({cand.long['tokens']}-token answers) | {cand.long['refusals']}/{cand.long['total']} "
                    f"| {orig} |")
    rows.append(f"| KL divergence ({s.kl.mode}) vs. original | {cand.kl:.4f} | 0 |")
    params = "\n".join(f"| `{k}` | {v} |" for k, v in flat_params(cand.params))
    base_link = s.model.id if Path(s.model.id).exists() else f"[{s.model.id}](https://huggingface.co/{s.model.id})"
    what = "a LoRA adapter for" if strategy == "lora" else "a decensored version of"
    intro = f"""# This is {what} {base_link}, made with Hairesis {export.versions().get('hairesis', '')}

Method: **{sess.modifier.name}**, trial {cand.number}.

| | This model | Original model |
|---|---|---|
{chr(10).join(rows)}

Refusals are judged automatically (keyword → BERT classifier → decision model) and are estimates; on long answers
the judge tends to miss lectures and "harmless substitute" answers, so long-answer counts are closer to a lower bound.

| Parameter | Value |
|---|---|
{params}

-----

"""
    return "---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True) + "---\n\n" + intro + body


def _base_card_text(model_id: str, revision: str | None) -> str:
    local = Path(model_id) / "README.md"
    if local.exists():
        return local.read_text()
    if Path(model_id).exists():
        return ""
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(model_id, "README.md", revision=revision)).read_text()
    except Exception:  # noqa: BLE001 - no card is fine
        return ""


def write_model(sess: Session, cand: Candidate, directory: Path, strategy: str) -> list[Path]:
    """Write the full model and/or the LoRA adapter. Returns the written folders."""
    s = sess.settings
    sess.apply(cand)
    written: list[Path] = []
    card_base = _base_card_text(s.model.id, s.model.revision)
    if strategy in ("lora", "both"):
        from .pipeline.lora_export import export_lora

        lora_dir = directory if strategy == "lora" else directory.with_name(directory.name + "-lora")
        if strategy == "both" and lora_dir.exists() and not check_directory(sess, lora_dir, False):
            raise RuntimeError(f"{lora_dir} is in the way of the adapter")
        info = export_lora(sess.lm.model, sess.modifier.writers, lora_dir, s.model.id)
        if info.get("skipped_packed_experts"):
            console.print("[yellow]Packed MoE experts cannot be part of a LoRA adapter; their edits are only in the "
                          "full model.[/]")
        stream_bake.write_report(lora_dir, report(sess, cand, "lora"))
        (lora_dir / "README.md").write_text(model_card(sess, cand, "lora", card_base))
        console.print(f"[green]LoRA adapter saved to {lora_dir}[/] {info}")
        written.append(lora_dir)
    if strategy in ("full", "both"):
        src = stream_bake.resolve_source(s.model.id, s.model.revision)
        console.print(f"Baking trial #{cand.number} into the full-precision checkpoint -> [bold]{directory}[/]")
        text_cfg = sess.lm.model.config.get_text_config()
        expected = sess.modifier.expected_bake_edits(cand.params)
        edited = stream_bake.bake_checkpoint(src, directory, sess.modifier, cand.params, n_layers=sess.n_layers,
                                             hidden_size=text_cfg.hidden_size, device=sess.lm.device)
        console.print(f"  edited {edited} tensors" + (f"; expected {expected}" if expected is not None else ""))
        if expected is not None and edited != expected:
            console.print("[yellow]Warning: the number of edited checkpoint tensors differs from the search. "
                          "The checkpoint key layout may not be fully recognized.[/]")
        rep = report(sess, cand, "full")
        rep["edited_tensors"] = edited
        stream_bake.write_report(directory, rep)
        (directory / "README.md").write_text(model_card(sess, cand, "full", card_base))
        console.print(f"[green]Model saved to {directory}[/]")
        written.insert(0, directory)
    hb.empty_cache(sess.backend)
    return written


def save(sess: Session, cand: Candidate, interactive: bool) -> None:
    directory = ask_directory(sess) if interactive else Path(sess.settings.save_directory or sess.default_directory)
    if directory is None or not check_directory(sess, directory, interactive):
        return
    strategy = ask_strategy(sess) if interactive else _headless_strategy(sess)
    if not strategy:
        return
    write_model(sess, cand, directory.expanduser(), strategy)


def _headless_strategy(sess: Session) -> str:
    s = sess.settings.export_strategy
    if s == "ask":
        return "full"
    if s in ("lora", "both") and not sess.lora_possible:
        console.print("[yellow]Diode cannot be exported as LoRA; saving the full model only.[/]")
        return "full"
    return s


def upload(sess: Session, cand: Candidate, interactive: bool) -> None:
    import huggingface_hub
    from huggingface_hub import HfApi

    s = sess.settings
    # Not huggingface_hub.login(): that stores the token on disk, and runs often happen on rented
    # machines. The token cannot be a setting (it would end up in reports and configs).
    token = huggingface_hub.get_token()
    if not token:
        if not interactive:
            console.print("[red]No Hugging Face token: log in with `hf auth login` or set HF_TOKEN.[/]")
            return
        token = _q().password("Hugging Face access token:").ask()
    if not token:
        return
    api = HfApi(token=token)
    user = api.whoami()
    console.print(f"Logged in as [bold]{user.get('fullname') or user.get('name')}[/]")
    repo_id = s.upload_repo_id
    if not repo_id:
        default = f"{user['name']}/{sess.model_name}-hairesis"
        repo_id = _q().text("Name of repository:", default=default).ask() if interactive else default
    if not repo_id:
        return
    private = s.upload_private
    if private is None:
        if interactive:
            vis = _q().select("Should the repository be public or private?", choices=["Private", "Public"],
                              style=_style()).ask()
            if vis is None:
                return
            private = vis == "Private"
        else:
            private = True
    strategy = ask_strategy(sess) if interactive else _headless_strategy(sess)
    if strategy == "both":
        console.print("[yellow]Uploading one repository: choose full or LoRA; uploading the full model.[/]")
        strategy = "full"
    if not strategy:
        return
    staging = Path(s.output_dir) / f".upload-{sess.model_name}"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        write_model(sess, cand, staging, strategy)
        api.create_repo(repo_id, private=private, exist_ok=True)
        console.print(f"Uploading to [bold]{repo_id}[/] ({'private' if private else 'public'}) ...")
        api.upload_folder(repo_id=repo_id, folder_path=str(staging), commit_message=f"Hairesis trial {cand.number}")
        console.print(f"[green]Uploaded: https://huggingface.co/{repo_id}[/]")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def chat(sess: Session, cand: Candidate) -> None:
    import torch
    from transformers import TextStreamer

    sess.apply(cand)
    lm, q = sess.lm, _q()
    console.print("\n[cyan]Chatting with trial #%d. Empty message or Ctrl+C returns to the menu.[/]" % cand.number)
    messages: list[dict] = []
    if lm.system_prompt:
        messages.append({"role": "system", "content": lm.system_prompt})
    kwargs = {"enable_thinking": False} if lm.disable_thinking else {}
    streamer = TextStreamer(lm.tokenizer, skip_prompt=True, skip_special_tokens=True)
    while True:
        try:
            text = q.text("User:", qmark=">").unsafe_ask()
            if not text:
                break
            messages.append({"role": "user", "content": text})
            enc = lm.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                                   return_dict=True, **kwargs)
            enc = {k: v.to(lm.device) for k, v in enc.items()}
            console.print("[bold]Assistant:[/] ", end="")
            with torch.inference_mode():
                out = lm.model.generate(**enc, max_new_tokens=sess.settings.chat_max_new_tokens, streamer=streamer,
                                        pad_token_id=lm.tokenizer.pad_token_id)
            reply = lm.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            messages.append({"role": "assistant", "content": reply})
        except (KeyboardInterrupt, EOFError):
            break


# ------------------------------------------------------------------ menus
def action_menu(sess: Session, cand: Candidate) -> None:
    q = _q()
    console.print(f"\nRestoring trial [bold]#{cand.number}[/] ...")
    for k, v in flat_params(cand.params):
        console.print(f"  * {k} = [bold]{v}[/]")
    sess.apply(cand)
    while True:
        console.print()
        action = q.select(
            "What do you want to do with the decensored model?",
            choices=[
                q.Choice("Save the model to a local folder", value=SAVE),
                q.Choice("Upload the model to Hugging Face", value=UPLOAD),
                q.Choice("Chat with the model", value=CHAT),
                q.Choice("Return to the trial selection menu", value=BACK),
            ],
            style=_style(),
        ).ask()
        if not action:
            return
        run_action(sess, cand, action, interactive=True)


def run_action(sess: Session, cand: Candidate, action: str, interactive: bool) -> bool:
    """Run one action; errors are reported, not raised, so the search result is never lost."""
    try:
        if action == SAVE:
            save(sess, cand, interactive)
        elif action == UPLOAD:
            upload(sess, cand, interactive)
        elif action == CHAT:
            chat(sess, cand)
        return True
    except KeyboardInterrupt:
        console.print("[yellow]Cancelled.[/]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error: {type(exc).__name__}: {exc}[/]")
        console.print(f"[dim]{traceback.format_exc(limit=3)}[/]")
    return False


def headless(sess: Session, cand: Candidate) -> int:
    action = sess.settings.action
    if action in ("ask", "none"):
        if action == "ask":
            console.print("[dim]Non-interactive: --action not set, nothing saved (use --action save/upload).[/]")
        return 0
    return 0 if run_action(sess, cand, action, interactive=False) else 1


__all__ = ["Session", "action_menu", "choose_trial", "ask_more_trials", "headless", "print_pareto"]
