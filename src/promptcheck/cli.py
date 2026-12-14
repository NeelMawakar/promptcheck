"""Command line entry point."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .cases import CaseFileError, load


def _validate(paths: list[str]) -> int:
    failed = False
    for path in paths:
        try:
            suite = load(path)
        except CaseFileError as e:
            failed = True
            for p in e.problems:
                print(p.format(e.filename), file=sys.stderr)
        else:
            runs = sum(c.repeat for c in suite.cases)
            print(f"{path}: ok ({len(suite.cases)} cases, {runs} runs)")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="promptcheck", description="Regression tests for LLM prompts.")
    parser.add_argument("--version", action="version", version=f"promptcheck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check case files and report every problem")
    v.add_argument("files", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _validate(args.files)
    return 2  # unreachable: argparse requires a command


if __name__ == "__main__":
    sys.exit(main())
