"""Paired comparison of two stored runs.

Each case gets a score: the fraction of its repeats whose job passed (an errored
job counts as a failure). Cases present in both runs are paired, and the
per-case difference `score_b - score_a` is what we study. The overall change is
the mean of those differences, with a percentile bootstrap confidence interval:
resample the paired differences with replacement, take each resample's mean,
and read off the alpha/2 and 1-alpha/2 quantiles (Efron, "Bootstrap methods:
another look at the jackknife", Annals of Statistics 1979; Efron & Tibshirani,
"An Introduction to the Bootstrap", 1993, ch. 13).

The unit of resampling is the case, not the repeat: repeats of one case are not
independent evidence about the prompt, and cases are what a user adds or removes.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .graders import JobGrade, job_passed
from .runner import RunResult


@dataclass(frozen=True)
class CaseDelta:
    case_id: str
    before: float  # pass rate in run A
    after: float   # pass rate in run B
    status: str    # "improved" | "regressed" | "unchanged"

    @property
    def delta(self) -> float:
        return self.after - self.before


@dataclass(frozen=True)
class Comparison:
    cases: list[CaseDelta]
    only_in_a: list[str]
    only_in_b: list[str]
    mean_delta: float
    ci_low: float
    ci_high: float
    confidence: float

    def count(self, status: str) -> int:
        return sum(1 for c in self.cases if c.status == status)

    @property
    def significant(self) -> bool:
        """True when the interval excludes zero."""
        return self.ci_low > 0 or self.ci_high < 0


def case_scores(results: list[RunResult], grades: list[JobGrade]) -> dict[str, float]:
    """Pass rate per case: passing jobs / jobs."""
    passed: dict[str, int] = {}
    total: dict[str, int] = {}
    for r in results:
        total[r.case_id] = total.get(r.case_id, 0) + 1
        ok = r.ok and job_passed(grades, r.case_id, r.repeat)
        passed[r.case_id] = passed.get(r.case_id, 0) + int(ok)
    return {c: passed[c] / total[c] for c in total}


def bootstrap_ci(values: list[float], confidence: float = 0.95, resamples: int = 10_000,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of `values`.

    Deterministic for a given seed, so a CI check does not flake. Quantiles use
    linear interpolation between order statistics.
    """
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if resamples < 100:
        raise ValueError("use at least 100 resamples")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    alpha = 1 - confidence
    return _quantile(means, alpha / 2), _quantile(means, 1 - alpha / 2)


def _quantile(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def compare(a: dict[str, float], b: dict[str, float], confidence: float = 0.95,
            resamples: int = 10_000, seed: int = 0, tolerance: float = 1e-9) -> Comparison:
    """Pair two score tables by case id. Cases in only one run are listed, not guessed at."""
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("the runs have no case ids in common")
    rows = []
    for c in shared:
        d = b[c] - a[c]
        status = "improved" if d > tolerance else "regressed" if d < -tolerance else "unchanged"
        rows.append(CaseDelta(c, a[c], b[c], status))
    deltas = [r.delta for r in rows]
    lo, hi = bootstrap_ci(deltas, confidence, resamples, seed)
    return Comparison(rows, sorted(set(a) - set(b)), sorted(set(b) - set(a)),
                      sum(deltas) / len(deltas), lo, hi, confidence)
