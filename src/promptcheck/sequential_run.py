"""Run two case files against each other in random batches and stop as soon as `SequentialTest` is decisive."""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, replace

from .cases import Suite
from .compare import case_scores
from .graders import JobGrade, grade_results
from .judge import grade_judges
from .providers import Provider
from .runner import RunConfig, RunResult, run_suite
from .sequential import SequentialTest


@dataclass
class SideLog:
    results: list[RunResult]
    grades: list[JobGrade]


@dataclass
class SequentialResult:
    verdict: str | None        # "regression", "safe" or None (undecided after every case)
    cases_used: int            # cases the test consumed before it stopped
    cases_run: int             # cases actually executed (a batch finishes before the test looks again)
    cases_total: int
    mean_delta: float          # over the cases used
    log_capital: float
    a: SideLog
    b: SideLog
    only_in_a: list[str]
    only_in_b: list[str]


async def run_sequential(a: Suite, b: Suite, provider: Provider, config: RunConfig, *, fns_a=None, fns_b=None,
                         tolerance: float = 0.05, alpha: float = 0.05, batch: int = 4, seed: int = 0,
                         judge: bool = True) -> SequentialResult:
    if batch < 1:
        raise ValueError("batch must be at least 1")
    by_a, by_b = {c.id: c for c in a.cases}, {c.id: c for c in b.cases}
    shared = sorted(set(by_a) & set(by_b))
    if not shared:
        raise ValueError("the two case files have no case ids in common")
    random.Random(seed).shuffle(shared)
    test = SequentialTest(len(shared), tolerance, alpha)
    logs = (SideLog([], []), SideLog([], []))
    deltas: list[float] = []
    run = 0
    for start in range(0, len(shared), batch):
        ids = shared[start:start + batch]
        scores = []
        for suite, by, log, fns in ((a, by_a, logs[0], fns_a), (b, by_b, logs[1], fns_b)):
            sub = replace(suite, cases=[by[i] for i in ids])
            results = await run_suite(sub, provider, config)
            grades = grade_results(sub, results, fns)
            if judge and any(g["type"] == "llm_judge" for c in sub.cases for g in c.expect):
                grades += await grade_judges(sub, results, provider, config)
            log.results += results
            log.grades += grades
            scores.append(case_scores(results, grades))
        run += len(ids)
        for i in ids:  # look after every case, in the random order
            d = scores[1][i] - scores[0][i]
            deltas.append(d)
            if test.update(d):
                return _result(test, deltas, run, len(shared), logs, a, b)
    return _result(test, deltas, run, len(shared), logs, a, b)


def _result(test, deltas, run, total, logs, a, b) -> SequentialResult:
    ids_a, ids_b = {c.id for c in a.cases}, {c.id for c in b.cases}
    return SequentialResult(test.verdict, test.t, run, total, sum(deltas[:test.t]) / max(1, test.t),
                            test.log_hedged, logs[0], logs[1], sorted(ids_a - ids_b), sorted(ids_b - ids_a))
