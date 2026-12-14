"""Command line entry point."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

from . import __version__
from pathlib import Path

from .graders import GraderSetupError, grade_results, job_passed, load_functions
from .cases import CaseFileError, load
from .compare import case_scores, compare
from .providers import FakeProvider
from .runner import RunConfig, run_suite
from .store import CachedProvider, Pricing, Store, StoreError

DEFAULT_DB = ".promptcheck/promptcheck.db"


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
    try:
        fns = load_functions(suite, Path(args.file).resolve().parent)
        store = Store(args.db)
    except (GraderSetupError, StoreError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with store:
        provider = FakeProvider() if args.no_cache else CachedProvider(FakeProvider(), store)
        try:
            pricing = Pricing(args.price_in, args.price_out)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        run_id = store.start_run(suite.name, suite.model, suite.prompt, config)
        try:
            results = asyncio.run(run_suite(suite, provider, config))
            store.finish_run(run_id, results, pricing)
            grades = grade_results(suite, results, fns)
            store.save_grades(run_id, grades)
        except BaseException:
            store.discard_run(run_id)  # interrupted or failed: leave no empty run behind
            raise
        summary = store.summary(run_id)
    failed = 0
    for r in results:
        status = "ok" if r.ok else f"ERROR {r.error}"
        mine = [g for g in grades if g.case_id == r.case_id and g.repeat == r.repeat]
        if job_passed(grades, r.case_id, r.repeat):
            verdict = "PASS"
        else:
            failed += 1
            verdict = "FAIL: " + "; ".join(f"[{g.type}] {g.detail}" for g in mine if not g.passed)
        print(f"{r.case_id}#{r.repeat}\t{status}\t{r.attempts} attempt(s)\t{json.dumps(r.output) if r.output is not None else ''}\t{verdict}")
    print(f"graded: {len(results) - failed}/{len(results)} jobs passed")
    print(f"run {run_id}: {summary.jobs} jobs, {summary.errors} errors, {summary.cache_hits} cache hits, "
          f"{summary.input_tokens}+{summary.output_tokens} tokens, ${summary.cost_usd:.4f}")
    return 0 if failed == 0 else 1


def _runs(args: argparse.Namespace) -> int:
    try:
        store = Store(args.db)
    except StoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with store:
        if args.clear_cache:
            print(f"cleared {store.cache_clear()} cached responses")
            return 0
        for s in store.list_runs(args.limit):
            when = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(s.started_at))
            print(f"{s.id}\t{when} UTC\t{s.suite}\t{s.model}\t{s.jobs} jobs\t{s.errors} errors\t"
                  f"{s.cache_hits} cached\t${s.cost_usd:.4f}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    try:
        store = Store(args.db)
    except StoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with store:
        try:
            scores = []
            for rid in (args.run_a, args.run_b):
                results = store.results(rid)
                scores.append(case_scores(results, store.grades(rid)))
            cmp = compare(scores[0], scores[1], args.confidence, args.resamples, args.seed)
        except (StoreError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    for c in cmp.cases:
        if c.status != "unchanged" or args.all:
            print(f"{c.case_id}\t{c.status}\t{c.before:.2f} -> {c.after:.2f}")
    for name, ids in (("only in run A", cmp.only_in_a), ("only in run B", cmp.only_in_b)):
        if ids:
            print(f"{name} (not compared): {', '.join(ids)}")
    print(f"{len(cmp.cases)} paired cases: {cmp.count('improved')} improved, "
          f"{cmp.count('regressed')} regressed, {cmp.count('unchanged')} unchanged")
    verdict = "excludes" if cmp.significant else "includes"
    print(f"mean change in pass rate: {cmp.mean_delta:+.3f}, {cmp.confidence:.0%} bootstrap CI "
          f"[{cmp.ci_low:+.3f}, {cmp.ci_high:+.3f}] (interval {verdict} zero)")
    if args.fail_below is not None and cmp.ci_high < -args.fail_below:
        print(f"regression: the whole interval is below -{args.fail_below}")
        return 1
    return 0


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
    r.add_argument("--db", default=DEFAULT_DB, help="SQLite file for runs and cache (default %(default)s)")
    r.add_argument("--no-cache", action="store_true", help="always call the provider; still records the run")
    r.add_argument("--price-in", type=float, default=0.0, help="dollars per million input tokens")
    r.add_argument("--price-out", type=float, default=0.0, help="dollars per million output tokens")
    h = sub.add_parser("runs", help="list stored runs, or clear the response cache")
    h.add_argument("--db", default=DEFAULT_DB)
    h.add_argument("--limit", type=int, default=20)
    h.add_argument("--clear-cache", action="store_true")
    c = sub.add_parser("compare", help="compare two stored runs case by case, with a bootstrap interval")
    c.add_argument("run_a", type=int, help="baseline run id")
    c.add_argument("run_b", type=int, help="new run id")
    c.add_argument("--db", default=DEFAULT_DB)
    c.add_argument("--confidence", type=float, default=0.95)
    c.add_argument("--resamples", type=int, default=10_000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--all", action="store_true", help="also list unchanged cases")
    c.add_argument("--fail-below", type=float, metavar="X",
                   help="exit 1 when the whole interval lies below -X (a regression larger than X)")
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _validate(args.files)
    if args.command == "run":
        return _run(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "runs":
        return _runs(args)
    return 2  # unreachable: argparse requires a command


if __name__ == "__main__":
    sys.exit(main())
