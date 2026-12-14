"""Command line entry point."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from . import __version__
from .cases import CaseFileError, load
from .providers import FakeProvider
from .runner import RunConfig, run_suite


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


def _run(args: argparse.Namespace) -> int:
    try:
        suite = load(args.file)
        config = RunConfig(args.concurrency, args.retries, args.timeout, args.backoff)
    except CaseFileError as e:
        for p in e.problems:
            print(p.format(e.filename), file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if suite.model != "fake":
        print(f"error: model {suite.model!r} has no provider yet; only 'fake' is available", file=sys.stderr)
        return 2
    results = asyncio.run(run_suite(suite, FakeProvider(), config))
    for r in results:
        status = "ok" if r.ok else f"ERROR {r.error}"
        print(f"{r.case_id}#{r.repeat}\t{status}\t{r.attempts} attempt(s)\t{json.dumps(r.output) if r.output is not None else ''}")
    return 0 if all(r.ok for r in results) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="promptcheck", description="Regression tests for LLM prompts.")
    parser.add_argument("--version", action="version", version=f"promptcheck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check case files and report every problem")
    v.add_argument("files", nargs="+")
    r = sub.add_parser("run", help="run a case file and print each output (grading comes later)")
    r.add_argument("file")
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--retries", type=int, default=2)
    r.add_argument("--timeout", type=float, default=30.0, help="seconds per attempt")
    r.add_argument("--backoff", type=float, default=0.5, help="base retry delay in seconds")
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _validate(args.files)
    if args.command == "run":
        return _run(args)
    return 2  # unreachable: argparse requires a command


if __name__ == "__main__":
    sys.exit(main())
