# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command-line entry point.

    hairesis doctor [--device KIND] [--benchmark]
    hairesis run [--config FILE] [--model.id ID] [--search.n-trials N] ...  (see `hairesis run --help`)
"""

from __future__ import annotations

import argparse
import os
import sys


def _doctor(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="hairesis doctor", description="Diagnose the GPU/PyTorch environment.")
    p.add_argument("--device", help="Force a backend: cuda|rocm|xpu|mps|cpu")
    p.add_argument("--benchmark", action="store_true", help="Also measure bf16 matmul throughput")
    args = p.parse_args(argv)
    from . import doctor

    return doctor.run(args.device, args.benchmark)


def _run(argv: list[str]) -> int:
    # --config is handled before pydantic-settings so the TOML source sees it.
    if "--config" in argv:
        i = argv.index("--config")
        if i + 1 >= len(argv):
            print("--config needs a file path", file=sys.stderr)
            return 2
        os.environ["HAIRESIS_CONFIG"] = argv[i + 1]
        argv = argv[:i] + argv[i + 2 :]

    from .config import Settings
    from .run import run

    settings = Settings(_cli_parse_args=argv, _cli_prog_name="hairesis run")
    return run(settings)


COMMANDS = {"doctor": _doctor, "run": _run}


def main(argv: list[str] | None = None) -> int:
    from .backend import configure_process_env

    configure_process_env()  # before torch touches a device
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        print("Commands: " + ", ".join(COMMANDS))
        return 0 if (not argv or argv[0] in ("-h", "--help")) else 2
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
