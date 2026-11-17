# SPDX-License-Identifier: AGPL-3.0-or-later
"""Interactive prompts. Every prompt has a CLI flag equivalent; in
non-interactive mode the flag value (or a safe default) is used."""

from __future__ import annotations

import sys

from rich.prompt import IntPrompt, Prompt


def interactive(non_interactive: bool) -> bool:
    return not non_interactive and sys.stdin.isatty()


def choose(question: str, choices: list[str], default: str, non_interactive: bool) -> str:
    if not interactive(non_interactive):
        return default
    return Prompt.ask(question, choices=choices, default=default)


def choose_index(question: str, n: int, default: int, non_interactive: bool) -> int:
    if not interactive(non_interactive):
        return default
    while True:
        value = IntPrompt.ask(question, default=default)
        if 0 <= value < n:
            return value


def text(question: str, default: str, non_interactive: bool) -> str:
    if not interactive(non_interactive):
        return default
    return Prompt.ask(question, default=default)
