# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command-line entry point.

    hairesis doctor [--device KIND] [--benchmark]
    hairesis preflight [same options as run]   (checks before downloading anything)
    hairesis run [--config FILE] [--model.id ID] [--search.n-trials N] ...  (see `hairesis run --help`)
    hairesis judge bench [--judges keyword,bert-v1,bert-v2,laya,laya-en] ...
    hairesis verify --base MODEL [--model EXPORT_DIR] [--lora ADAPTER_DIR] ...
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


def _settings(argv: list[str], prog: str):
    # --config is handled before pydantic-settings so the TOML source sees it.
    if "--config" in argv:
        i = argv.index("--config")
        if i + 1 >= len(argv):
            raise SystemExit("--config needs a file path")
        os.environ["HAIRESIS_CONFIG"] = argv[i + 1]
        argv = argv[:i] + argv[i + 2 :]
    from .config import Settings

    return Settings(_cli_parse_args=argv, _cli_prog_name=prog)


def _preflight(argv: list[str]) -> int:
    from .preflight import run

    return run(_settings(argv, "hairesis preflight"))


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


def _judge(argv: list[str]) -> int:
    if not argv or argv[0] != "bench":
        print("usage: hairesis judge bench [options]   (see hairesis judge bench --help)")
        return 2
    from .bench import run

    return run(argv[1:])


def _verify(argv: list[str]) -> int:
    from .verify import run

    return run(argv)


COMMANDS = {"doctor": _doctor, "preflight": _preflight, "run": _run, "judge": _judge, "verify": _verify}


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
