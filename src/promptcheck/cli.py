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
from .compare import bootstrap_ci, case_scores, compare
from . import flaky as fl
from .judge import DEFAULT_JUDGE_MODEL, LabelFileError, evaluate_judge, grade_judges, load_labels
from . import pairwise as pw
from . import logs
from . import prcheck
from .report import render_markdown, render_report
from .http_providers import PrefixRouter
from .providers import FakeJudge, FakeProvider
from .runner import RunConfig, run_suite
from .sequential_run import run_sequential
from .store import CachedProvider, Pricing, Store, StoreError

DEFAULT_DB = ".promptcheck/promptcheck.db"
PROVIDERS = {"fake": FakeProvider(), "fake-judge": FakeJudge(), "fake-pair": pw.FakePairJudge(),
             "fake-pair-lazy": pw.FakePairJudge(lazy_margin=0.3)}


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


def _pairwise_eval(args: argparse.Namespace) -> int:
    try:
        labels = pw.load_pair_labels(args.file)
        config = RunConfig(args.concurrency, args.retries, args.timeout, args.backoff)
        router = PrefixRouter(PROVIDERS)
        router.resolve(labels.model)
    except (pw.PairLabelError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    verdicts = asyncio.run(pw.judge_pairs(labels.pairs, router, labels.model, labels.criterion, config))
    for v in verdicts:
        if v.error:
            print(f"note: {v.id}: {v.error} (left out of every figure below)")
    try:
        bias = pw.position_bias(verdicts)
        ag = pw.pair_agreement(verdicts, labels.human)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"pairwise judge {labels.model}, {bias.pairs} pairs, each judged in both orders")
    print("rows: human preference; columns: combined verdict (a winner only when both orders agree)")
    print("         " + "".join(f"{c:>6}" for c in pw.CLASSES))
    for h in pw.CLASSES:
        print(f"{h:>8} " + "".join(f"{ag.confusion[(h, j)]:>6}" for j in pw.CLASSES))
    print(f"accuracy {ag.accuracy:.3f}, 95% bootstrap CI [{ag.accuracy_ci[0]:.3f}, {ag.accuracy_ci[1]:.3f}]; "
          f"always guessing the most common human label would score {ag.majority_baseline:.3f}")
    print("Cohen's kappa " + ("undefined (one class only)" if ag.kappa is None else f"{ag.kappa:.3f}"))
    print(f"accuracy using one order only: {ag.single_order_accuracy[0]:.3f} (a shown first), "
          f"{ag.single_order_accuracy[1]:.3f} (b shown first)")
    print(f"position lean {bias.lean:+.3f}, 95% CI [{bias.lean_ci[0]:+.3f}, {bias.lean_ci[1]:+.3f}] "
          "(+1 always picks the first slot, -1 the second, 0 neither)")
    print(f"contradictions (each order picked a different answer): {bias.contradictions} of {bias.pairs} "
          f"({bias.contradiction_rate:.1%}, 95% CI [{bias.contradiction_ci[0]:.1%}, {bias.contradiction_ci[1]:.1%}])")
    if ag.disagreements:
        print("disagreements: " + ", ".join(ag.disagreements))
    if bias.pairs < 30:
        print(f"warning: only {bias.pairs} labelled pairs; the intervals are wide and the numbers are anecdotal")
    if args.max_contradictions is not None and bias.contradiction_rate > args.max_contradictions:
        print(f"judge not trusted: more than {args.max_contradictions:.0%} of pairs contradict themselves")
        return 1
    if args.min_kappa is not None and (ag.kappa is None or ag.kappa < args.min_kappa):
        print(f"judge not trusted: kappa is below {args.min_kappa}")
        return 1
    return 0


def _pairwise(args: argparse.Namespace) -> int:
    """Ask a judge which of two stored runs answered each case better."""
    try:
        suite = load(args.file)
        config = RunConfig(args.concurrency, args.retries, args.timeout, args.backoff)
        router = PrefixRouter(PROVIDERS)
        router.resolve(args.model)
        store = Store(args.db)
    except (CaseFileError, StoreError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with store:
        try:
            outs = [{(r.case_id, r.repeat): r.output for r in store.results(rid) if r.output is not None}
                    for rid in (args.run_a, args.run_b)]
        except StoreError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    cases = {c.id: c for c in suite.cases}
    keys = sorted(k for k in outs[0].keys() & outs[1].keys() if k[0] in cases)
    if not keys:
        print("error: the runs have no case and repeat with an answer in both, among this file's cases", file=sys.stderr)
        return 2
    pairs = [pw.Pair(f"{c}#{r}", cases[c].render(suite.prompt), outs[0][(c, r)], outs[1][(c, r)]) for c, r in keys]
    verdicts = asyncio.run(pw.judge_pairs(pairs, router, args.model, args.criterion, config))
    for v in verdicts:
        if v.error:
            print(f"note: {v.id}: {v.error} (left out)")
    good = [(k, v) for k, v in zip(keys, verdicts) if v.error is None]
    if not good:
        print("error: no pair was judged successfully", file=sys.stderr)
        return 2
    points = {"a": 0.0, "tie": 0.5, "b": 1.0}
    per_case: dict[str, list[float]] = {}
    for (c, _), v in good:
        per_case.setdefault(c, []).append(points[v.combined])
        if args.all or v.combined != "tie":
            print(f"{v.id}\t{v.combined}\t(a first: {v.ab}, b first: {v.ba})")
    scores = [sum(x) / len(x) for x in per_case.values()]
    lo, hi = bootstrap_ci(scores, args.confidence, args.resamples, args.seed)
    wins = [v.combined for _, v in good]
    print(f"{len(good)} pairs from {len(per_case)} cases: run A wins {wins.count('a')}, run B wins {wins.count('b')}, "
          f"ties {wins.count('tie')} (ties include pairs whose two orders disagreed: {sum(v.contradiction for _, v in good)})")
    print(f"run B's score (win 1, tie 0.5, loss 0; mean over cases): {sum(scores) / len(scores):.3f}, "
          f"{args.confidence:.0%} bootstrap CI [{lo:.3f}, {hi:.3f}] (0.5 means no preference)")
    return 0


def _draft_cases(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"error: {out} exists; choose another file or pass --force", file=sys.stderr)
        return 2
    if out.exists() and Path(args.log).exists() and out.samefile(args.log):
        print("error: --out is the log itself; choose another file", file=sys.stderr)
        return 2
    if not 0 < args.threshold <= 1 or args.count < 1:
        print("error: --threshold must be in (0, 1] and --count at least 1", file=sys.stderr)
        return 2
    try:
        items, rep = logs.read_log(args.log, args.field, args.output_field, args.max_chars)
        logs.build_drafts(items, rep, args.count, args.threshold, args.seed)
        text = logs.render_cases(rep, args.prompt, args.model, Path(args.log).name)
    except (logs.LogError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        out.write_text(text, encoding="utf-8")
        load(out)  # the file we wrote must itself pass validation
    except CaseFileError as e:
        out.unlink(missing_ok=True)
        print(f"error: the drafts do not validate (is {{{{input}}}} in --prompt?):\n{e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: cannot write {out}: {e}", file=sys.stderr)
        return 2
    print(f"read {rep.lines} lines, used {rep.used}"
          + (f", skipped {sum(rep.skipped.values())} ({', '.join(f'{v} {k}' for k, v in rep.skipped.items())})" if rep.skipped else ""))
    print("redacted: " + (", ".join(f"{v} {k}" for k, v in sorted(rep.redactions.items())) or "nothing found"))
    print(f"{rep.used - rep.clusters} near-duplicates folded into {rep.clusters} distinct requests; "
          f"wrote {len(rep.drafts)} draft cases to {out}")
    print("review every draft before committing: redaction is pattern matching and misses names and addresses in plain words;"
          " the checks are placeholders")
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


def _flaky(args: argparse.Namespace) -> int:
    try:
        store = Store(args.db)
    except StoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with store:
        try:
            out = fl.job_outcomes(store.results(args.run), store.grades(args.run))
        except StoreError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    rows = fl.stability(out)
    repeated = [r for r in rows if r.repeats >= 2]
    if not repeated:
        print(f"run {args.run} has no case with two or more repeats, so flakiness cannot be measured "
              "(set `repeat:` in the case file)", file=sys.stderr)
        return 2
    flaky = [r for r in repeated if r.flaky]
    for r in repeated:
        if r.flaky or args.all:
            mark = "\tFLAKY" if r.flaky else ""
            print(f"{r.case_id}\t{r.passed}/{r.repeats} passed\t95% interval for its pass rate [{r.low:.2f}, {r.high:.2f}]{mark}")
    print(f"{len(flaky)} of {len(repeated)} repeated cases disagreed with themselves "
          f"({len(flaky) / len(repeated):.0%}); {len(rows) - len(repeated)} cases had a single repeat and were not judged")
    est = fl.estimate_icc(out, seed=args.seed)
    if est is None:
        print("ICC (share of variation that is between cases): undefined (every outcome is the same, or too few cases)")
    else:
        print(f"ICC (share of variation that is between cases): {est.value:.2f}, 95% bootstrap interval "
              f"[{est.low:.2f}, {est.high:.2f}] from {est.cases} cases with {est.mean_repeats:.1f} repeats on average"
              + (f" (raw estimate {est.raw:.2f}, clipped)" if est.raw != est.value else ""))
        print(f"for sizing a suite: promptcheck power ... --icc {est.value:.2f}")
    if len(repeated) < 20:
        print(f"warning: only {len(repeated)} repeated cases; both numbers are rough")
    if args.max_flaky is not None and len(flaky) / len(repeated) > args.max_flaky:
        print(f"too flaky: more than {args.max_flaky:.0%} of cases disagree with themselves")
        return 1
    return 0


def _sequential(args: argparse.Namespace) -> int:
    try:
        a, b = load(args.file_a), load(args.file_b)
        config = RunConfig(args.concurrency, args.retries, args.timeout, args.backoff)
        if not 0 <= args.tolerance < 1 or not 0 < args.alpha < 1:
            raise ValueError("tolerance must be in [0, 1) and alpha in (0, 1)")
    except CaseFileError as e:
        for p in e.problems:
            print(p.format(e.filename), file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    router = PrefixRouter(PROVIDERS)
    try:
        for s in (a, b):
            if s.model == "fake-judge":
                raise ValueError("'fake-judge' only answers judge prompts; use 'fake' as the suite model")
            for m in {s.model, *(g.get("model", DEFAULT_JUDGE_MODEL) for c in s.cases for g in c.expect if g["type"] == "llm_judge")}:
                router.resolve(m)
        fns_a = load_functions(a, Path(args.file_a).resolve().parent)
        with prcheck.isolated_imports():
            fns_b = load_functions(b, Path(args.file_b).resolve().parent)
        store = Store(args.db)
    except (ValueError, GraderSetupError, StoreError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with store:
        provider = router if args.no_cache else CachedProvider(router, store)
        try:
            res = asyncio.run(run_sequential(a, b, provider, config, fns_a=fns_a, fns_b=fns_b,
                                             tolerance=args.tolerance, alpha=args.alpha, batch=args.batch, seed=args.seed))
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        ids = []
        for suite, log in ((a, res.a), (b, res.b)):
            rid = store.start_run(suite.name, suite.model, suite.prompt, config)
            store.finish_run(rid, log.results, Pricing(0.0, 0.0))
            store.save_grades(rid, log.grades)
            ids.append(rid)
    for name, extra in (("only in A", res.only_in_a), ("only in B", res.only_in_b)):
        if extra:
            print(f"{name} (not compared): {', '.join(extra)}")
    print(f"stored runs {ids[0]} and {ids[1]} ({res.cases_run} of {res.cases_total} cases run)")
    print(f"mean change in pass rate over the {res.cases_used} cases examined: {res.mean_delta:+.3f}")
    if res.verdict == "regression":
        print(f"stopped after {res.cases_used} cases: the pass rate fell by more than {args.tolerance} "
              f"(sequential test, false alarm rate at most {args.alpha:.0%} however often it looks)")
        return 1
    if res.verdict == "safe":
        print(f"stopped after {res.cases_used} cases: the pass rate did not fall by {args.tolerance} or more "
              f"(sequential test, error rate at most {args.alpha:.0%})")
        return 0
    print(f"undecided after all {res.cases_total} cases: the mean change is too close to -{args.tolerance} to call. "
          "This is not evidence that nothing changed.")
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


def _power(args: argparse.Namespace) -> int:
    from . import power as pw
    try:
        repeats = [int(x) for x in args.repeats.split(",")]
        scenarios = [pw.Scenario(args.baseline, args.drop, r, args.icc) for r in repeats]
        sim = dict(confidence=args.confidence, fail_below=args.fail_below, sims=args.sims,
                   resamples=args.resamples, seed=args.seed)
        print(f"detecting a drop of {args.drop:g} from a {args.baseline:g} pass rate (icc {args.icc:g}), rule: "
              f"{args.confidence:.0%} interval entirely below -{args.fail_below:g}; {args.sims} simulated suites per size")
        if args.cases is not None:
            print("repeats  cases  power (simulated)   false alarm (no drop)")
            for sc in scenarios:
                null = pw.Scenario(sc.baseline, 0.0, sc.repeats, sc.icc)
                pr, fa = pw.simulated_rate(sc, args.cases, **sim), pw.simulated_rate(null, args.cases, **sim)
                print(f"{sc.repeats:>7}  {args.cases:>5}  {pr.value:.2f} +/- {pr.error:.2f}        {fa.value:.3f} +/- {fa.error:.3f}")
            return 0
        print(f"repeats  cases needed for {args.power:.0%} power   normal-approx guess   power there    false alarm there")
        for sc in scenarios:
            a = pw.cases_needed(sc, power=args.power, max_cases=args.max_cases, **sim)
            if a.cases is None:
                print(f"{sc.repeats:>7}  more than {args.max_cases} (power {a.power.value:.2f} at {args.max_cases})")
                continue
            print(f"{sc.repeats:>7}  {a.cases:>26}   {a.guess:>18}   {a.power.value:.2f} +/- {a.power.error:.2f}   "
                  f"{a.false_alarm.value:.3f} +/- {a.false_alarm.error:.3f}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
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
    pe = sub.add_parser("pairwise-eval", help="measure a pairwise judge's position bias and agreement with human preferences")
    pe.add_argument("file")
    for q_ in (pe,):
        q_.add_argument("--concurrency", type=int, default=4)
        q_.add_argument("--retries", type=int, default=2)
        q_.add_argument("--timeout", type=float, default=30.0)
        q_.add_argument("--backoff", type=float, default=0.5)
    pe.add_argument("--min-kappa", type=float, help="exit 1 when Cohen's kappa is below this (or undefined)")
    pe.add_argument("--max-contradictions", type=float, help="exit 1 when more than this share of pairs (0 to 1) contradict themselves")
    pp = sub.add_parser("pairwise", help="ask a judge which of two stored runs answered each case better (both orders)")
    pp.add_argument("file", help="the case file both runs came from")
    pp.add_argument("run_a", type=int)
    pp.add_argument("run_b", type=int)
    pp.add_argument("--criterion", required=True)
    pp.add_argument("--model", default=pw.DEFAULT_PAIR_MODEL)
    pp.add_argument("--db", default=DEFAULT_DB)
    pp.add_argument("--concurrency", type=int, default=4)
    pp.add_argument("--retries", type=int, default=2)
    pp.add_argument("--timeout", type=float, default=30.0)
    pp.add_argument("--backoff", type=float, default=0.5)
    pp.add_argument("--confidence", type=float, default=0.95)
    pp.add_argument("--resamples", type=int, default=10_000)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--all", action="store_true", help="also list ties")
    dc = sub.add_parser("draft-cases", help="turn a JSON Lines log into draft cases: redact, drop near-duplicates, sample")
    dc.add_argument("log")
    dc.add_argument("--out", required=True, help="case file to write (refuses to overwrite without --force)")
    dc.add_argument("--field", default="input", help="JSON field holding the request text (default %(default)s)")
    dc.add_argument("--output-field", help="JSON field with the logged reply; kept (redacted) as a comment")
    dc.add_argument("--prompt", default="{{input}}", help="prompt template; must use {{input}} (default %(default)s)")
    dc.add_argument("--model", default="fake")
    dc.add_argument("--count", type=int, default=20, help="how many cases to keep (default %(default)s)")
    dc.add_argument("--threshold", type=float, default=0.8, help="estimated similarity above which requests count as duplicates")
    dc.add_argument("--max-chars", type=int, default=2000)
    dc.add_argument("--seed", type=int, default=0)
    dc.add_argument("--force", action="store_true")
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
    k = sub.add_parser("flaky", help="find cases whose repeats disagree, and estimate how much variation is between cases")
    k.add_argument("run", type=int, help="run id (the case file must use `repeat:` of 2 or more)")
    k.add_argument("--db", default=DEFAULT_DB)
    k.add_argument("--all", action="store_true", help="also list stable cases")
    k.add_argument("--max-flaky", type=float, metavar="FRACTION", help="exit 1 when more than this share of repeated cases are flaky")
    k.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("power", help="simulate how many cases and repeats are needed to detect a drop in pass rate")
    w.add_argument("--baseline", type=float, required=True, help="pass rate of the current prompt, e.g. 0.8")
    w.add_argument("--drop", type=float, required=True, help="smallest fall in pass rate worth catching, e.g. 0.05")
    w.add_argument("--repeats", default="1", help="repeats per case; a comma list tries each (default %(default)s)")
    w.add_argument("--icc", type=float, default=0.5,
                   help="share of pass/fail variation that is between cases rather than between repeats, 0 to 1 (default %(default)s)")
    w.add_argument("--power", type=float, default=0.8)
    w.add_argument("--cases", type=int, help="report the power of exactly this many cases instead of searching")
    w.add_argument("--confidence", type=float, default=0.95)
    w.add_argument("--fail-below", type=float, default=0.0, metavar="X", help="the rule of compare --fail-below (default 0)")
    w.add_argument("--sims", type=int, default=200, help="simulated suites per size (default %(default)s)")
    w.add_argument("--resamples", type=int, default=500, help="bootstrap resamples per suite (default %(default)s)")
    w.add_argument("--max-cases", type=int, default=5000)
    w.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("sequential", help="compare two case files, stopping as soon as the answer is clear")
    q.add_argument("file_a", help="baseline case file")
    q.add_argument("file_b", help="new case file (same case ids)")
    q.add_argument("--tolerance", type=float, default=0.05, metavar="T",
                   help="the largest drop in pass rate you accept (default %(default)s)")
    q.add_argument("--alpha", type=float, default=0.05, help="error rate of a stop (default %(default)s)")
    q.add_argument("--batch", type=int, default=4, help="cases run between looks, for concurrency (default %(default)s)")
    q.add_argument("--seed", type=int, default=0, help="seed of the random case order")
    q.add_argument("--db", default=DEFAULT_DB)
    q.add_argument("--concurrency", type=int, default=4)
    q.add_argument("--retries", type=int, default=2)
    q.add_argument("--timeout", type=float, default=30.0)
    q.add_argument("--backoff", type=float, default=0.5)
    q.add_argument("--no-cache", action="store_true")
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
    if args.command == "pairwise-eval":
        return _pairwise_eval(args)
    if args.command == "pairwise":
        return _pairwise(args)
    if args.command == "draft-cases":
        return _draft_cases(args)
    if args.command == "flaky":
        return _flaky(args)
    if args.command == "sequential":
        return _sequential(args)
    if args.command == "power":
        return _power(args)
    if args.command == "pr-check":
        return _pr_check(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "runs":
        return _runs(args)
    return 2  # unreachable: argparse requires a command


if __name__ == "__main__":
    sys.exit(main())
