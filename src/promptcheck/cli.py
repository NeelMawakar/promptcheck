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
from .judge import DEFAULT_JUDGE_MODEL, LabelFileError, evaluate_judge, grade_judges, load_labels
from . import prcheck
from .report import render_markdown, render_report
from .http_providers import PrefixRouter
from .providers import FakeJudge, FakeProvider
from .runner import RunConfig, run_suite
from .store import CachedProvider, Pricing, Store, StoreError

DEFAULT_DB = ".promptcheck/promptcheck.db"
PROVIDERS = {"fake": FakeProvider(), "fake-judge": FakeJudge()}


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
    return _execute(args)[0]


def _execute(args: argparse.Namespace) -> tuple[int, int | None]:
    """Run one case file. Returns (exit code, run id); the id is None when nothing was recorded."""
    try:
        suite = load(args.file)
        config = RunConfig(args.concurrency, args.retries, args.timeout, args.backoff)
    except CaseFileError as e:
        for p in e.problems:
            print(p.format(e.filename), file=sys.stderr)
        return 2, None
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2, None
    router = PrefixRouter(PROVIDERS)
    judge_models = {g.get("model", DEFAULT_JUDGE_MODEL) for c in suite.cases for g in c.expect if g["type"] == "llm_judge"}
    try:
        if suite.model == "fake-judge":
            raise ValueError("'fake-judge' only answers judge prompts; use 'fake' as the suite model")
        for m in [suite.model, *sorted(judge_models)]:
            router.resolve(m)  # fails before any call if the model is unknown or its key is missing
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2, None
    try:
        fns = load_functions(suite, Path(args.file).resolve().parent)
        store = Store(args.db)
    except (GraderSetupError, StoreError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2, None
    with store:
        provider = router
        if not args.no_cache:
            provider = CachedProvider(provider, store)
        try:
            pricing = Pricing(args.price_in, args.price_out)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2, None
        run_id = store.start_run(suite.name, suite.model, suite.prompt, config)
        try:
            results = asyncio.run(run_suite(suite, provider, config))
            store.finish_run(run_id, results, pricing)
            grades = grade_results(suite, results, fns)
            if judge_models:
                grades += asyncio.run(grade_judges(suite, results, provider, config))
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
    return (0 if failed == 0 else 1), run_id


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


def _judge_eval(args: argparse.Namespace) -> int:
    try:
        labels = load_labels(args.file)
        config = RunConfig(args.concurrency, args.retries, args.timeout, args.backoff)
    except (LabelFileError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    router = PrefixRouter(PROVIDERS)
    try:
        router.resolve(labels.model)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    ag, notes = asyncio.run(evaluate_judge(labels, router, config))
    for n in notes:
        print(f"note: {n}")
    print(f"judge {labels.model} vs human labels, {ag.n} items (pass threshold {labels.pass_score})")
    print(f"             judge pass   judge fail")
    print(f"human pass   {ag.tp:>10}   {ag.fn:>10}")
    print(f"human fail   {ag.fp:>10}   {ag.tn:>10}")
    print(f"accuracy {ag.accuracy:.3f}, 95% bootstrap CI [{ag.accuracy_ci[0]:.3f}, {ag.accuracy_ci[1]:.3f}]; "
          f"always guessing the majority label would score {ag.majority_baseline:.3f}")
    print("Cohen's kappa " + ("undefined (all labels and verdicts are one class)" if ag.kappa is None else f"{ag.kappa:.3f}"))
    if ag.disagreements:
        print("disagreements: " + ", ".join(ag.disagreements))
    if ag.n < 30:
        print(f"warning: only {ag.n} labelled items; the interval is wide and the numbers are anecdotal")
    if args.min_kappa is not None and (ag.kappa is None or ag.kappa < args.min_kappa):
        print(f"judge not trusted: kappa is below {args.min_kappa}")
        return 1
    return 0


def _pr_check(args: argparse.Namespace) -> int:
    cases = Path(args.file).resolve()
    try:
        root = prcheck.repo_root(cases.parent)
        rel = cases.relative_to(root).as_posix()
        base = prcheck.merge_base(root, args.base)
        if not prcheck.exists_at(root, base, rel):
            print(f"{rel} does not exist at {base[:10]}: nothing to compare against, passing")
            return 0
        db = args.db
        run_args = dict(concurrency=args.concurrency, retries=args.retries, timeout=args.timeout,
                        backoff=args.backoff, db=db, no_cache=args.no_cache, price_in=0.0, price_out=0.0)
        ids = []
        with prcheck.temp_dir() as tmp:
            prcheck.extract(root, base, Path(tmp))
            print(f"baseline: {rel} at {base[:10]}")
            with prcheck.isolated_imports():
                ids.append(_execute(argparse.Namespace(file=str(Path(tmp) / rel), **run_args))[1])
            print("this change:")
            with prcheck.isolated_imports():
                ids.append(_execute(argparse.Namespace(file=str(cases), **run_args))[1])
    except (prcheck.GitError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if None in ids:
        print("error: a run could not be completed, so there is nothing to compare", file=sys.stderr)
        return 2
    return _compare(argparse.Namespace(run_a=ids[0], run_b=ids[1], db=db, confidence=0.95, resamples=10_000,
                                       seed=0, all=False, html=args.html, markdown=args.markdown,
                                       fail_below=args.fail_below))


def _compare(args: argparse.Namespace) -> int:
    try:
        store = Store(args.db)
    except StoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with store:
        try:
            scores = []
            data = []
            for rid in (args.run_a, args.run_b):
                results, grades = store.results(rid), store.grades(rid)
                data.append((results, grades))
                scores.append(case_scores(results, grades))
            cmp = compare(scores[0], scores[1], args.confidence, args.resamples, args.seed)
            page = md = ""
            if args.markdown:
                md = render_markdown(store.summary(args.run_a), store.summary(args.run_b), cmp, args.fail_below)
            if args.html:
                page = render_report(store.summary(args.run_a), store.summary(args.run_b), cmp,
                                     data[0][0], data[1][0], data[0][1], data[1][1])
        except (StoreError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    for path, text in ((args.html, page), (args.markdown, md)):
        if path:
            try:
                Path(path).write_text(text, encoding="utf-8")
            except OSError as e:
                print(f"error: cannot write {path}: {e}", file=sys.stderr)
                return 2
            print(f"wrote {path}")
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
    j = sub.add_parser("judge-eval", help="measure how well an LLM judge agrees with human labels")
    j.add_argument("file")
    j.add_argument("--concurrency", type=int, default=4)
    j.add_argument("--retries", type=int, default=2)
    j.add_argument("--timeout", type=float, default=30.0)
    j.add_argument("--backoff", type=float, default=0.5)
    j.add_argument("--min-kappa", type=float, help="exit 1 when Cohen's kappa is below this (or undefined)")
    c = sub.add_parser("compare", help="compare two stored runs case by case, with a bootstrap interval")
    c.add_argument("run_a", type=int, help="baseline run id")
    c.add_argument("run_b", type=int, help="new run id")
    c.add_argument("--db", default=DEFAULT_DB)
    c.add_argument("--confidence", type=float, default=0.95)
    c.add_argument("--resamples", type=int, default=10_000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--html", metavar="FILE", help="also write a self-contained HTML report")
    c.add_argument("--markdown", metavar="FILE", help="also write a short Markdown summary")
    c.add_argument("--all", action="store_true", help="also list unchanged cases")
    c.add_argument("--fail-below", type=float, metavar="X",
                   help="exit 1 when the whole interval lies below -X (a regression larger than X)")
    p = sub.add_parser("pr-check", help="run a case file at the merge base and now, and fail on a regression")
    p.add_argument("file", help="case file inside a git repository")
    p.add_argument("--base", required=True, help="git ref of the target branch, e.g. origin/main")
    p.add_argument("--fail-below", type=float, default=0.05, metavar="X",
                   help="fail when the whole interval lies below -X (default %(default)s)")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--html", metavar="FILE")
    p.add_argument("--markdown", metavar="FILE")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--backoff", type=float, default=0.5)
    p.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _validate(args.files)
    if args.command == "run":
        return _run(args)
    if args.command == "judge-eval":
        return _judge_eval(args)
    if args.command == "pr-check":
        return _pr_check(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "runs":
        return _runs(args)
    return 2  # unreachable: argparse requires a command


if __name__ == "__main__":
    sys.exit(main())
