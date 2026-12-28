"""Early stopping that stays valid when the result is checked after every case.

The problem: if you run a bootstrap comparison after each new case and stop the first time the interval looks
decisive, the chance of a false alarm is far above the nominal 5% (every look is another chance). The fix is a test
whose guarantee holds at all times at once: a test by betting (Shafer & Vovk, "Game-Theoretic Foundations for
Probability and Finance", 2019; Waudby-Smith & Ramdas, "Estimating means of bounded random variables by betting",
JRSS-B 2024, which this follows, including the finite-population version with predictable plug-in bets).

Set-up. Cases are visited in random order. Case i has a change in pass rate d_i in [-1, 1]; we rescale to
y_i = (d_i + 1) / 2 in [0, 1]. The question is about the suite's own mean change `mu` against a tolerance T:
  * "regression": the mean drop is worse than T (mu < -T),
  * "safe":       the mean drop is smaller than T (mu > -T).
The null hypothesis is mu = -T, i.e. a population mean m = (1 - T) / 2 on the y scale. A gambler who believes the
null bets against it: capital K+ grows if the data run above m, K- if below, and each starts at 1. Under the null,
no betting strategy can grow capital in expectation (it is a nonnegative supermartingale), so by Ville's inequality
the chance that capital *ever* reaches 1/alpha is at most alpha, however often we look. We stop when the hedged
capital (K+ + K-) / 2 reaches 1/alpha; the larger side names the verdict.

Cases come without replacement from a finite suite of N cases, so after t-1 cases with sum S the null's mean for the
next one is not m but m_t = (N*m - S) / (N - t + 1) (Waudby-Smith & Ramdas, section on finite populations). Using it
keeps the supermartingale property exact, and when m_t leaves [0, 1] the null is impossible and the capital is
infinite: late in a run the test can be certain.

Bets are predictable (use only earlier cases): lambda_t = sqrt(2 ln(1/alpha) / (var_{t-1} * t * ln(1+t))), capped at
0.5/m_t (or 0.5/(1-m_t)) so capital never reaches zero. var is a running variance with a prior of 1/4 (the largest
possible for [0,1]).

What is NOT promised: the target is this suite's own mean change, not that of cases you might add later; and if the
sequence never stops it ends "undecided", which is not evidence of no difference.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

EPS = 1e-12


class SequentialTest:
    def __init__(self, n_total: int, tolerance: float = 0.0, alpha: float = 0.05):
        if n_total < 1:
            raise ValueError("n_total must be at least 1")
        if not 0 <= tolerance < 1:
            raise ValueError("tolerance must be in [0, 1)")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.n_total, self.tolerance, self.alpha = n_total, tolerance, alpha
        self.m = (1 - tolerance) / 2
        self.t = 0
        self._sum = 0.0
        self._ss = 0.0          # sum of squared deviations from the running mean, for the variance
        self._mean = 0.0
        self.log_up = 0.0       # log K+: evidence that mu > -tolerance
        self.log_down = 0.0     # log K-: evidence that mu < -tolerance
        self.verdict: str | None = None

    @property
    def log_hedged(self) -> float:
        hi, lo = max(self.log_up, self.log_down), min(self.log_up, self.log_down)
        if hi == math.inf:
            return math.inf
        return hi + math.log1p(math.exp(lo - hi)) - math.log(2)

    def update(self, delta: float) -> str | None:
        """Feed the next case's change in pass rate (b - a). Returns the verdict once reached, else None."""
        if self.verdict is not None:
            return self.verdict
        if self.t >= self.n_total:
            raise ValueError("more observations than n_total")
        if not -1 - EPS <= delta <= 1 + EPS:
            raise ValueError("a change in pass rate must be between -1 and 1")
        y = min(1.0, max(0.0, (delta + 1) / 2))
        t = self.t + 1
        m_t = (self.n_total * self.m - self._sum) / (self.n_total - t + 1)
        if m_t > 1 + EPS:      # the rest of the suite cannot lift the mean to the null value
            self.log_down = math.inf
        elif m_t < -EPS:       # even all zeros would leave the mean above the null value
            self.log_up = math.inf
        else:
            m_t = min(1.0, max(0.0, m_t))
            var = (0.25 + self._ss) / (self.t + 1)  # only cases before this one
            lam = math.sqrt(2 * math.log(1 / self.alpha) / (var * t * math.log(1 + t)))
            lam_up = min(lam, 0.5 / m_t) if m_t > 0 else lam
            lam_down = min(lam, 0.5 / (1 - m_t)) if m_t < 1 else lam
            self.log_up += math.log1p(lam_up * (y - m_t))
            self.log_down += math.log1p(-lam_down * (y - m_t))
        self.t = t
        self._sum += y
        d = y - self._mean
        self._mean += d / t
        self._ss += d * (y - self._mean)
        if self.log_hedged >= math.log(1 / self.alpha) - EPS:
            self.verdict = "safe" if self.log_up > self.log_down else "regression"
        return self.verdict


def sequence(deltas: list[float], tolerance: float = 0.0, alpha: float = 0.05) -> tuple[str | None, int]:
    """Run the test over `deltas` in the given order. Returns (verdict or None, cases used)."""
    test = SequentialTest(len(deltas), tolerance, alpha)
    for d in deltas:
        if test.update(d):
            return test.verdict, test.t
    return None, test.t


def peeking_bootstrap(deltas: list[float], tolerance: float, alpha: float, min_cases: int, resamples: int,
                      rng: random.Random) -> tuple[str | None, int]:
    """The naive rule the sequential test replaces: after each case, rerun the ordinary bootstrap interval and
    stop at the first one that is entirely on one side of -tolerance. Used only to measure how badly it fails."""
    from .compare import bootstrap_ci
    for t in range(min_cases, len(deltas) + 1):
        lo, hi = bootstrap_ci(deltas[:t], 1 - alpha, resamples, rng.randrange(2**31))
        if hi < -tolerance:
            return "regression", t
        if lo > -tolerance:
            return "safe", t
    return None, len(deltas)


@dataclass(frozen=True)
class Population:
    """A made-up suite: per-case changes in pass rate, with a known mean."""
    deltas: list[float]

    @property
    def mean(self) -> float:
        return sum(self.deltas) / len(self.deltas)


def population(n: int, mean: float, rng: random.Random, spread: float = 0.3) -> Population:
    """n changes in [-1, 1] with mean exactly `mean` (to float precision): random values, shifted to the mean
    and clipped, then the remaining error spread over the unclipped ones."""
    if not -1 <= mean <= 1:
        raise ValueError("mean must be in [-1, 1]")
    vals = [min(1.0, max(-1.0, rng.gauss(mean, spread))) for _ in range(n)]
    for _ in range(100):
        err = mean - sum(vals) / n
        if abs(err) < 1e-12:
            break
        free = [i for i, v in enumerate(vals) if (err > 0 and v < 1) or (err < 0 and v > -1)]
        if not free:
            break
        for i in free:
            vals[i] = min(1.0, max(-1.0, vals[i] + err * n / len(free)))
    return Population(vals)


@dataclass(frozen=True)
class Outcome:
    stopped_regression: float   # share of trials that ended "regression"
    stopped_safe: float
    undecided: float
    mean_cases: float
    trials: int


def simulate(pop: Population, tolerance: float, alpha: float, trials: int, seed: int,
             rule: str = "sequential", resamples: int = 200, min_cases: int = 10) -> Outcome:
    """Visit the population's cases in a fresh random order `trials` times and apply `rule`
    ('sequential' or 'peeking')."""
    rng = random.Random(seed)
    counts: dict[str | None, int] = {"regression": 0, "safe": 0, None: 0}
    used = 0
    for _ in range(trials):
        order = pop.deltas[:]
        rng.shuffle(order)
        if rule == "sequential":
            v, n = sequence(order, tolerance, alpha)
        elif rule == "peeking":
            v, n = peeking_bootstrap(order, tolerance, alpha, min_cases, resamples, rng)
        else:
            raise ValueError("rule must be 'sequential' or 'peeking'")
        counts[v] += 1
        used += n
    return Outcome(counts["regression"] / trials, counts["safe"] / trials, counts[None] / trials,
                   used / trials, trials)


def _table() -> None:
    """`python -m promptcheck.sequential`: the simulation rows quoted in the README, from one fixed seed."""
    rng = random.Random(1)
    print("100 made-up cases, alpha 0.05, 2000 random orders per row")
    for label, mean, tol in (("mean on tolerance", -0.10, 0.10), ("mean 0, tolerance 0", 0.0, 0.0),
                             ("drop 0.20, tolerance 0.10", -0.20, 0.10), ("drop 0.02, tolerance 0.10", -0.02, 0.10),
                             ("drop 0.30, tolerance 0.05", -0.30, 0.05)):
        o = simulate(population(100, mean, rng), tol, 0.05, 2000, 1)
        print(f"{label}: regression {o.stopped_regression:.3f}, safe {o.stopped_safe:.3f}, "
              f"undecided {o.undecided:.3f}, mean cases {o.mean_cases:.1f}")
    pop = population(50, 0.0, rng)
    n = simulate(pop, 0.0, 0.05, 300, 3, rule="peeking", resamples=200, min_cases=10)
    s = simulate(pop, 0.0, 0.05, 2000, 3)
    print(f"50 cases, mean 0, tolerance 0: peeking bootstrap wrong stops {n.stopped_regression + n.stopped_safe:.3f} "
          f"(300 orders); sequential {s.stopped_regression + s.stopped_safe:.4f} (2000 orders)")


if __name__ == "__main__":
    _table()
