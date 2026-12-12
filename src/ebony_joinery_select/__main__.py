"""Module entrypoint for `python3 -m ebony_joinery_select`."""

from __future__ import annotations

import sys
from typing import Sequence

from ebony_joinery_select.cli import run_cli


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI command and return process exit code."""
    try:
        return run_cli(argv)
    except KeyboardInterrupt:
        return 130


def _entrypoint() -> None:
    code = main(sys.argv[1:])
    raise SystemExit(code)


if __name__ == "__main__":
    _entrypoint()
