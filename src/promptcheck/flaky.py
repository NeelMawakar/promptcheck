"""Which cases are flaky, and how much of the pass/fail variation is real difference between cases?

Input: one stored run in which cases were repeated. A job is a pass or a fail (an errored job is a fail, as in
`compare.case_scores`). Two separate questions:

1. Per case: did repeats of the *same* input disagree? A case with both passes and fails is flagged as flaky, and its
   pass rate gets a Wilson score interval (Wilson 1927) so a "2 of 3" is shown to be as vague as it is. A case whose
   repeats all agree is not flagged, however few repeats there were; with r repeats a case that fails 5% of the time
   looks stable with probability 0.95^r, which is why the report prints how many cases *could* have shown
   disagreement and the repeat count.

2. For the whole suite: the intraclass correlation (ICC), the share of pass/fail variance that lies between cases
   rather than between repeats of one case. ICC near 1: cases differ, repeats add little. Near 0: cases look alike
   and randomness dominates, so more repeats help as much as more cases. This is the `--icc` input of
   `promptcheck power`. It is estimated by one-way analysis of variance (Fisher 1925; Searle, Casella & McCulloch,
   "Variance Components", 1992, ch. 3) with the unbalanced group size r0 = (N - sum(r_i^2)/N) / (n - 1), and
   a percentile bootstrap over cases for its interval. The ANOVA estimator can come out below 0 or above 1 for small
   samples; it is clipped, and the raw value is kept.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .graders import JobGrade, job_passed
from .runner import RunResult


@dataclass(frozen=True)
class CaseStability:
    case_id: str
    passed: int
    repeats: int
    low: float    # Wilson interval of the pass rate
    high: float

    @property
    def rate(self) -> float:
        return self.passed / self.repeats

    @property
    def flaky(self) -> bool:
        return 0 < self.passed < self.repeats


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n < 1 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n >= 1")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def job_outcomes(results: list[RunResult], grades: list[JobGrade]) -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = {}
    for r in sorted(results, key=lambda r: (r.case_id, r.repeat)):
        out.setdefault(r.case_id, []).append(bool(r.ok and job_passed(grades, r.case_id, r.repeat)))
    return out


def stability(outcomes: dict[str, list[bool]]) -> list[CaseStability]:
    rows = []
    for cid, o in sorted(outcomes.items()):
        k, n = sum(o), len(o)
        lo, hi = wilson(k, n)
        rows.append(CaseStability(cid, k, n, lo, hi))
    return rows


@dataclass(frozen=True)
class Icc:
    raw: float      # ANOVA estimate, possibly outside [0, 1]
    value: float    # clipped
    low: float
    high: float
    cases: int      # cases with at least two repeats
    mean_repeats: float


def icc_from_counts(passed: list[int], repeats: list[int]) -> float | None:
    """One-way ANOVA estimate of the ICC for 0/1 outcomes. None if it is undefined (needs >= 2 groups, at least one
    with >= 2 repeats, and some variation)."""
    n = len(passed)
    N = sum(repeats)
    if n < 2 or N <= n:
        return None
    grand = sum(passed) / N
    ssb = sum(r * (k / r - grand) ** 2 for k, r in zip(passed, repeats))
    ssw = sum(k * (1 - k / r) for k, r in zip(passed, repeats))   # sum over groups of r * p(1-p)
    msb = ssb / (n - 1)
    msw = ssw / (N - n)
    r0 = (N - sum(r * r for r in repeats) / N) / (n - 1)
    denom = msb + (r0 - 1) * msw
    if denom <= 0:
        return None
    return (msb - msw) / denom


def estimate_icc(outcomes: dict[str, list[bool]], confidence: float = 0.95, resamples: int = 2000,
                 seed: int = 0) -> Icc | None:
    groups = [(sum(o), len(o)) for o in outcomes.values() if len(o) >= 2]
    if len(groups) < 2:
        return None
    raw = icc_from_counts([k for k, _ in groups], [r for _, r in groups])
    if raw is None:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(resamples):
        s = rng.choices(groups, k=len(groups))
        v = icc_from_counts([k for k, _ in s], [r for _, r in s])
        if v is not None:
            vals.append(min(1.0, max(0.0, v)))
    vals.sort()
    if len(vals) < resamples // 2:   # most resamples were degenerate: no honest interval
        low, high = 0.0, 1.0
    else:
        a = (1 - confidence) / 2
        low, high = vals[int(a * (len(vals) - 1))], vals[int((1 - a) * (len(vals) - 1))]
    return Icc(raw, min(1.0, max(0.0, raw)), low, high, len(groups), sum(r for _, r in groups) / len(groups))
