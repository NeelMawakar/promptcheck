import asyncio
import random
import textwrap

import pytest

from promptcheck.cli import main
from promptcheck.sequential import SequentialTest, population, sequence, simulate
from promptcheck.sequential_run import run_sequential
from promptcheck.cases import load
from promptcheck.providers import FakeProvider
from promptcheck.runner import RunConfig


def test_argument_checks():
    for bad in (dict(n_total=0), dict(n_total=5, tolerance=1), dict(n_total=5, tolerance=-0.1), dict(n_total=5, alpha=0),
                dict(n_total=5, alpha=1)):
        with pytest.raises(ValueError):
            SequentialTest(**bad)
    t = SequentialTest(3)
    with pytest.raises(ValueError):
        t.update(1.5)
    t2 = SequentialTest(1)
    t2.update(0.0)
    with pytest.raises(ValueError):
        t2.update(0.0)


def test_no_change_never_stops_early():
    assert sequence([0.0] * 50, tolerance=0.0) == (None, 50)


def test_clear_drop_and_clear_gain_stop_early():
    verdict, n = sequence([-1.0] * 60, tolerance=0.05)
    assert verdict == "regression" and n < 20
    verdict, n = sequence([0.0] * 60, tolerance=0.05)
    assert verdict == "safe" and n < 60


def test_population_has_exact_mean_and_range():
    rng = random.Random(3)
    for mean in (-0.9, -0.1, 0.0, 0.4, 1.0):
        p = population(80, mean, rng)
        assert abs(p.mean - mean) < 1e-9
        assert all(-1 <= d <= 1 for d in p.deltas)


def test_finite_population_certainty_at_the_end():
    # 10 cases, suite mean exactly -0.5 vs tolerance 0.1: after 9 cases the last one cannot rescue the null.
    # 10 cases, tolerance 0.1 (null mean 0.45 on the y scale). After 7 cases of y = 0 the other 3 would need
    # a mean of 1.5 to reach it: impossible, so the verdict is certain at case 7 even with alpha = 1e-12,
    # where betting alone could not get there.
    t = SequentialTest(10, tolerance=0.1, alpha=1e-12)
    for d in [-1.0] * 6:
        t.update(d)
    assert t.verdict is None
    t.update(-1.0)
    assert t.verdict == "regression" and t.t == 7


def test_verdict_is_sticky():
    t = SequentialTest(40, tolerance=0.0)
    for _ in range(40):
        t.update(-1.0)
    assert t.verdict == "regression" and t.t < 40
    seen = t.t
    t.update(1.0)
    assert t.t == seen


def test_false_alarms_stay_within_alpha_under_continuous_monitoring():
    """The point of the module: the suite's mean sits exactly on the tolerance, the test looks after every case,
    and a wrong stop (in either direction) must be rare. 2000 shuffles each; alpha 0.05, so allow up to 0.07."""
    rng = random.Random(11)
    for mean, tol in ((-0.10, 0.10), (0.0, 0.0), (-0.3, 0.3)):
        pop = population(60, mean, rng)
        out = simulate(pop, tol, 0.05, trials=2000, seed=5)
        assert out.stopped_regression + out.stopped_safe <= 0.07, (mean, out)


def test_wrong_direction_stops_are_rare_when_truth_is_off_the_boundary():
    rng = random.Random(2)
    pop = population(60, -0.02, rng)       # drop smaller than tolerance 0.1: "regression" would be wrong
    assert simulate(pop, 0.1, 0.05, 1000, 1).stopped_regression <= 0.05
    pop = population(60, -0.3, rng)        # drop larger than tolerance: "safe" would be wrong
    assert simulate(pop, 0.1, 0.05, 1000, 1).stopped_safe <= 0.05


def test_detects_real_changes_and_saves_cases():
    rng = random.Random(4)
    out = simulate(population(100, -0.3, rng), 0.05, 0.05, 300, 1)
    assert out.stopped_regression > 0.95 and out.mean_cases < 60
    out = simulate(population(100, 0.1, rng), 0.05, 0.05, 300, 1)
    assert out.stopped_safe > 0.9 and out.mean_cases < 90


def test_naive_peeking_breaks_the_limit():
    """Why the module exists: the same monitoring with the ordinary bootstrap interval gives far more false alarms."""
    rng = random.Random(8)
    pop = population(50, 0.0, rng)
    naive = simulate(pop, 0.0, 0.05, 80, 3, rule="peeking", resamples=150, min_cases=8)
    wrong = naive.stopped_regression + naive.stopped_safe
    assert wrong > 0.12
    sound = simulate(pop, 0.0, 0.05, 800, 3)
    assert sound.stopped_regression + sound.stopped_safe < wrong / 2


# ---- running two case files ----

def _suite(tmp_path, name, reply, ids=range(12)):
    cases = "\n".join(f"  - {{id: c{i}, vars: {{x: '{i}'}}, expect: [{{type: regex, pattern: ok{i}}}]}}" for i in ids)
    f = tmp_path / f"{name}.yaml"
    f.write_text(textwrap.dedent(f"""\
        name: {name}
        model: fake
        prompt: "{{{{x}}}}"
        params: {{fake_rules: [{reply}]}}
        cases:
        """) + cases + "\n")
    return f


def test_run_sequential_stops_early_on_a_regression(tmp_path):
    ids = range(40)
    good = _suite(tmp_path, "a", "{when: '.', reply: 'ok0 ok1 ok2 ok3 ok4 ok5 ok6 ok7 ok8 ok9 ok10 ok11 ok12 ok13 ok14 ok15 ok16 ok17 ok18 ok19 ok20 ok21 ok22 ok23 ok24 ok25 ok26 ok27 ok28 ok29 ok30 ok31 ok32 ok33 ok34 ok35 ok36 ok37 ok38 ok39'}", ids)
    bad = _suite(tmp_path, "b", "{when: '.', reply: 'nothing'}", ids)
    res = asyncio.run(run_sequential(load(str(good)), load(str(bad)), FakeProvider(), RunConfig(), batch=3, seed=1))
    assert res.verdict == "regression"
    assert res.cases_used < 40 and res.cases_run < 40 and res.cases_run - res.cases_used < 3
    assert res.mean_delta == -1.0
    assert len(res.a.results) == res.cases_run == len(res.b.results)


def test_run_sequential_same_files_is_safe_or_undecided_and_pairs_ids(tmp_path):
    a = _suite(tmp_path, "a", "{when: '.', reply: 'ok0 ok1'}", range(10))
    b = _suite(tmp_path, "b", "{when: '.', reply: 'ok0 ok1'}", range(5, 15))
    res = asyncio.run(run_sequential(load(str(a)), load(str(b)), FakeProvider(), RunConfig(), tolerance=0.0))
    assert res.verdict != "regression"
    assert res.only_in_a == [f"c{i}" for i in range(5)] and res.only_in_b == [f"c{i}" for i in range(10, 15)]
    assert res.cases_total == 5
    with pytest.raises(ValueError):
        asyncio.run(run_sequential(load(str(a)), load(str(_suite(tmp_path, "z", "{when: x, reply: y}", range(20, 22)))),
                                   FakeProvider(), RunConfig()))
    with pytest.raises(ValueError):
        asyncio.run(run_sequential(load(str(a)), load(str(b)), FakeProvider(), RunConfig(), batch=0))


def test_cli_exit_codes(tmp_path, capsys):
    ids = range(30)
    reply = "ok" + " ok".join(str(i) for i in ids)
    good = _suite(tmp_path, "a", f"{{when: '.', reply: '{reply}'}}", ids)
    bad = _suite(tmp_path, "b", "{when: '.', reply: 'nothing'}", ids)
    db = str(tmp_path / "db.sqlite")
    assert main(["sequential", str(good), str(bad), "--db", db]) == 1
    out = capsys.readouterr().out
    assert "fell by more than" in out and "stored runs" in out
    assert main(["sequential", str(good), str(good), "--db", db]) == 0
    assert "did not fall" in capsys.readouterr().out
    assert main(["sequential", str(good), str(good), "--db", db, "--alpha", "2"]) == 2
    assert main(["sequential", str(good), str(tmp_path / "missing.yaml"), "--db", db]) == 2


def test_hedged_capital_is_the_average_of_both_sides():
    import math
    t = SequentialTest(1000, tolerance=0.0, alpha=0.05)
    for d in (0.2, -0.1, 0.3):
        t.update(d)
    expect = math.log((math.exp(t.log_up) + math.exp(t.log_down)) / 2)
    assert t.log_hedged == pytest.approx(expect)
    assert t.log_up != t.log_down
    # first bet by hand: lambda = sqrt(2 ln 20 / (0.25/1 * 1 * ln 2)), capped at 0.5/m = 1; y = 0.6, m = 0.5
    t = SequentialTest(1000, tolerance=0.0, alpha=0.05)
    t.update(0.2)
    lam = min(math.sqrt(2 * math.log(20) / (0.25 / 1 * 1 * math.log(2))), 1.0)
    assert t.log_up == pytest.approx(math.log(1 + lam * (0.6 - 0.5 * 1000 / 1000)), rel=1e-6)
