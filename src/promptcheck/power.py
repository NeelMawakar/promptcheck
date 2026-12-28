"""How many cases (and repeats) does it take to notice that a prompt got worse?

The question depends on the test that will be used, so this module simulates that exact test: the paired
percentile-bootstrap interval of `compare.bootstrap_ci`, with the failure rule of `compare --fail-below X`
(the check fires when the whole interval is below -X; X = 0 means "the interval excludes zero on the bad side").

Generative model (the assumptions are the whole point, so they are small and explicit):
  * Each case has a pass probability p_i under the old prompt, drawn from Beta(p0*k, (1-p0)*k) with
    k = 1/icc - 1. `icc` is the intraclass correlation of pass/fail among repeats of the same case:
    0 means every case has the same probability p0 (all variation is between repeats); 1 means every case
    always passes or always fails (all variation is between cases).
  * The new prompt scales every case's probability by (1 - drop/p0), so the mean falls by exactly `drop`
    and no probability leaves [0, 1]. A drop that is concentrated on a few cases has more spread in the
    per-case differences than this, so it needs more cases than reported here.
  * A case's score is the fraction of its `repeats` that passed, drawn independently for each prompt.

A closed-form guess (normal approximation, n = ((z_{1-a/2} + z_power) * sd / drop)^2, with sd measured on a large
simulated sample of per-case differences) only starts the search; the answer reported is the smallest n whose
*simulated* power reaches the target, with its Monte Carlo error. Common random numbers (one seed per n) keep the
search repeatable.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist

from .compare import bootstrap_ci

MIN_CASES = 5


@dataclass(frozen=True)
class Scenario:
    baseline: float      # mean pass rate of the old prompt
    drop: float          # true fall in mean pass rate (0 for the false-alarm check)
    repeats: int
    icc: float

    def __post_init__(self) -> None:
        if not 0 < self.baseline < 1:
            raise ValueError("baseline must be between 0 and 1 (exclusive)")
        if not 0 <= self.drop <= self.baseline:
            raise ValueError("drop must be between 0 and the baseline pass rate")
        if self.repeats < 1 or self.repeats != int(self.repeats):
            raise ValueError("repeats must be a whole number, at least 1")
        if not 0 <= self.icc <= 1:
            raise ValueError("icc must be between 0 and 1")


def case_probability(s: Scenario, rng: random.Random) -> float:
    if s.icc == 0:
        return s.baseline
    if s.icc == 1:
        return 1.0 if rng.random() < s.baseline else 0.0
    k = 1 / s.icc - 1
    return rng.betavariate(s.baseline * k, (1 - s.baseline) * k)


def sample_deltas(s: Scenario, n: int, rng: random.Random) -> list[float]:
    """Observed (new - old) score of n simulated cases."""
    shrink = 1 - s.drop / s.baseline
    r = s.repeats
    out = []
    for _ in range(n):
        p = case_probability(s, rng)
        q = p * shrink
        old = sum(rng.random() < p for _ in range(r))
        new = sum(rng.random() < q for _ in range(r))
        out.append((new - old) / r)
    return out


def detects(deltas: list[float], confidence: float, fail_below: float, resamples: int, seed: int) -> bool:
    _, hi = bootstrap_ci(deltas, confidence, resamples, seed)
    return hi < -fail_below


@dataclass(frozen=True)
class Rate:
    hits: int
    sims: int

    @property
    def value(self) -> float:
        return self.hits / self.sims

    @property
    def error(self) -> float:
        """One standard error of the Monte Carlo estimate."""
        p = self.value
        return math.sqrt(max(p * (1 - p), 0.25 / self.sims) / self.sims)


def simulated_rate(s: Scenario, n: int, *, confidence: float = 0.95, fail_below: float = 0.0, sims: int = 200,
                   resamples: int = 500, seed: int = 0) -> Rate:
    """Fraction of simulated suites of n cases for which the failure rule fires."""
    rng = random.Random(f"{seed}/{n}")  # one stream per n: the search is repeatable and comparable across n
    hits = sum(detects(sample_deltas(s, n, rng), confidence, fail_below, resamples, rng.randrange(2**31))
               for _ in range(sims))
    return Rate(hits, sims)


def delta_sd(s: Scenario, seed: int = 0, n: int = 20_000) -> float:
    xs = sample_deltas(s, n, random.Random(f"sd/{seed}"))
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def analytic_power(s: Scenario, n: int, confidence: float = 0.95, fail_below: float = 0.0, sd: float | None = None) -> float:
    """Normal approximation of the power at n cases: P(mean + z*se < -fail_below) when the true mean is -drop."""
    sd = delta_sd(s) if sd is None else sd
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    se = sd / math.sqrt(n)
    return NormalDist().cdf((s.drop - fail_below) / se - z)


def analytic_cases(s: Scenario, power: float, confidence: float = 0.95, fail_below: float = 0.0, sd: float | None = None) -> int:
    if s.drop <= fail_below:
        raise ValueError("the drop to detect must be larger than --fail-below")
    sd = delta_sd(s) if sd is None else sd
    nd = NormalDist()
    z = nd.inv_cdf(1 - (1 - confidence) / 2) + nd.inv_cdf(power)
    return max(MIN_CASES, math.ceil((z * sd / (s.drop - fail_below)) ** 2))


@dataclass(frozen=True)
class Answer:
    scenario: Scenario
    cases: int | None        # None: not reached within max_cases
    guess: int               # the normal-approximation starting point
    power: Rate | None       # simulated power at `cases` (or at max_cases if not reached)
    false_alarm: Rate | None  # same suite size, no drop


def cases_needed(s: Scenario, *, power: float = 0.8, confidence: float = 0.95, fail_below: float = 0.0,
                 sims: int = 200, resamples: int = 500, seed: int = 0, max_cases: int = 5000) -> Answer:
    if not 0.5 <= power < 1:
        raise ValueError("power must be at least 0.5 and below 1")
    if s.drop == 0:
        raise ValueError("drop must be above 0 to ask how many cases detect it")
    cache: dict[int, Rate] = {}

    def at(n: int) -> Rate:
        if n not in cache:
            cache[n] = simulated_rate(s, n, confidence=confidence, fail_below=fail_below, sims=sims,
                                      resamples=resamples, seed=seed)
        return cache[n]

    def ok(n: int) -> bool:
        return at(n).value >= power

    guess = min(analytic_cases(s, power, confidence, fail_below, delta_sd(s, seed)), max_cases)
    if ok(guess):                      # walk down to a size that fails
        hi, lo = guess, max(MIN_CASES - 1, guess * 2 // 3)
        while lo >= MIN_CASES and ok(lo):
            hi, lo = lo, max(MIN_CASES - 1, lo * 2 // 3)
    else:                              # walk up to a size that passes
        lo, hi = guess, min(max_cases, guess * 3 // 2 + 1)
        while not ok(hi):
            if hi >= max_cases:
                return Answer(s, None, guess, at(hi), None)
            lo, hi = hi, min(max_cases, hi * 3 // 2 + 1)
    while hi - lo > max(1, hi // 50):  # bisect to within 2 percent
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    null = Scenario(s.baseline, 0.0, s.repeats, s.icc)
    fa = simulated_rate(null, hi, confidence=confidence, fail_below=fail_below, sims=sims, resamples=resamples, seed=seed)
    return Answer(s, hi, guess, at(hi), fa)
