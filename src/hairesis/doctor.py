# SPDX-License-Identifier: AGPL-3.0-or-later
"""``hairesis doctor``: environment diagnosis and GPU smoke test."""

from __future__ import annotations

import platform
import sys

import torch
from rich.console import Console
from rich.table import Table

from . import backend as hb
from .backend import capabilities, quant
from .pipeline.export import versions

console = Console()


def run(device: str | None = None, benchmark: bool = False) -> int:
    console.rule("[bold]Hairesis doctor")
    console.print(f"Python {platform.python_version()} on {platform.platform()}")
    for k, v in versions().items():
        console.print(f"  {k:<18} {v}")

    try:
        be = hb.detect(device)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Backend detection failed:[/] {exc}")
        return 1

    console.print(f"\n[bold]Backend:[/] {be.describe()}  (devices: {be.device_count})")
    if be.kind == "cpu":
        console.print(
            "[yellow]No GPU backend found.[/] Check that the PyTorch build matches your GPU "
            f"(torch {torch.__version__}). See README > Installation."
        )

    mem = hb.info(be)
    console.print(
        f"Memory: free {hb.fmt_bytes(mem.free)} / total {hb.fmt_bytes(mem.total)}"
        f"{'  (unified with system RAM, host available ' + hb.fmt_bytes(mem.host_available) + ')' if mem.unified else ''}"
    )

    caps = capabilities.probe(be, benchmark=benchmark)
    table = Table(title="Capabilities")
    table.add_column("Check")
    table.add_column("Result")
    for name in ("smoke_ok", "bf16", "fp16", "fp64", "sdpa", "linalg_solve", "svd_lowrank"):
        ok = getattr(caps, name)
        cell = "[green]yes[/]" if ok else "[red]no[/]"
        if ok and name in caps.cpu_fallbacks:
            cell = "[yellow]yes (CPU fallback)[/]"
        table.add_row(name, cell)
    if caps.matmul_tflops_bf16 is not None:
        table.add_row("bf16 matmul", f"{caps.matmul_tflops_bf16:.1f} TFLOPS")
    table.add_row("weight-only quant", "[green]int8, nf4[/] (built-in, incl. packed MoE experts)")
    q = quant.probe(be)
    table.add_row("bitsandbytes / torchao", f"{'yes' if q.bitsandbytes else 'no'} / {'yes' if q.torchao else 'no'} (optional)")
    console.print(table)

    for name, err in caps.errors.items():
        console.print(f"[dim]{name}: {err}[/]")
    for name, msg in caps.cpu_fallbacks.items():
        console.print(f"[yellow]{name}: works, but runs (partly) on the CPU on this backend[/] [dim]({msg})[/]")
    if not caps.fp64 and be.is_accelerator:
        console.print("[dim]No device FP64: fine, Hairesis accumulates in FP64 on the CPU.[/]")
    if not caps.smoke_ok:
        console.print(
            "[red]GPU smoke test failed.[/] Typical causes: PyTorch build lacks kernels for this GPU "
            f"(arch {be.arch or '?'}), driver/runtime mismatch, or missing device permissions "
            "(user must be in the 'video'/'render' groups)."
        )
        return 2
    if sys.version_info >= (3, 16):
        console.print("[yellow]Python >= 3.16 is untested.[/]")
    console.print("\n[green]All essential checks passed.[/]")
    return 0
