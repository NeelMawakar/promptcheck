import random

import pytest

from promptcheck import power as pw
from promptcheck.cli import main

SIM = dict(sims=150, resamples=300, seed=1)


def test_generative_model_matches_its_parameters():
    s = pw.Scenario(0.7, 0.1, 1, 0.4)
    rng = random.Random(0)
    ps = [pw.case_probability(s, rng) for _ in range(40_000)]
    mean = sum(ps) / len(ps)
    var = sum((p - mean) ** 2 for p in ps) / len(ps)
    assert mean == pytest.approx(0.7, abs=0.01)
    assert var / (0.7 * 0.3) == pytest.approx(0.4, abs=0.02)      # the intraclass correlation is what icc says
    d = pw.sample_deltas(s, 40_000, random.Random(1))
    assert sum(d) / len(d) == pytest.approx(-0.1, abs=0.01)       # the mean drop is exactly the requested drop


def test_icc_extremes():
    rng = random.Random(0)
    assert {pw.case_probability(pw.Scenario(0.6, 0.0, 1, 0), rng) for _ in range(5)} == {0.6}
    assert {pw.case_probability(pw.Scenario(0.6, 0.0, 1, 1), rng) for _ in range(200)} == {0.0, 1.0}


def test_no_drop_means_no_change_in_expectation_and_few_false_alarms():
    s = pw.Scenario(0.8, 0.0, 1, 0.5)
    rate = pw.simulated_rate(s, 100, **SIM)
    assert rate.value <= 0.10          # one-sided nominal rate is 2.5%; percentile bootstrap at n=100 is a little liberal


def test_power_grows_with_cases_and_with_drop():
    small = pw.simulated_rate(pw.Scenario(0.8, 0.1, 1, 0.5), 30, **SIM).value
    big = pw.simulated_rate(pw.Scenario(0.8, 0.1, 1, 0.5), 400, **SIM).value
    assert big > small + 0.4 and big > 0.95
    assert pw.simulated_rate(pw.Scenario(0.8, 0.02, 1, 0.5), 100, **SIM).value < 0.3


def test_normal_approximation_agrees_with_simulation_at_large_n():
    s = pw.Scenario(0.8, 0.05, 1, 0.5)
    sd = pw.delta_sd(s)
    n = pw.analytic_cases(s, 0.8, sd=sd)
    sim = pw.simulated_rate(s, n, sims=300, resamples=300, seed=2)
    assert abs(sim.value - 0.8) < 4 * sim.error + 0.03
    assert pw.analytic_power(s, n, sd=sd) == pytest.approx(0.8, abs=0.02)


def test_answer_reaches_target_and_a_clearly_smaller_suite_does_not():
    s = pw.Scenario(0.8, 0.1, 1, 0.5)
    a = pw.cases_needed(s, **SIM)
    assert a.cases is not None and a.power.value >= 0.8
    assert abs(a.cases - a.guess) <= 0.25 * a.guess
    fresh = pw.simulated_rate(s, a.cases, sims=300, resamples=300, seed=99)   # different seed than the search
    assert fresh.value >= 0.8 - 4 * fresh.error
    assert pw.simulated_rate(s, int(a.cases * 0.6), sims=300, resamples=300, seed=99).value < 0.8


def test_repeats_help_when_cases_vary_within_themselves():
    one = pw.cases_needed(pw.Scenario(0.8, 0.1, 1, 0.2), **SIM).cases
    five = pw.cases_needed(pw.Scenario(0.8, 0.1, 5, 0.2), **SIM).cases
    assert five < 0.6 * one


def test_repeatable_with_a_seed():
    s = pw.Scenario(0.8, 0.15, 1, 0.5)
    assert pw.cases_needed(s, **SIM) == pw.cases_needed(s, **SIM)


def test_reports_when_the_target_is_out_of_reach():
    a = pw.cases_needed(pw.Scenario(0.8, 0.01, 1, 0.9), max_cases=40, **SIM)
    assert a.cases is None and a.power.value < 0.8


def test_fail_below_raises_the_bar():
    s = pw.Scenario(0.8, 0.1, 1, 0.5)
    assert pw.cases_needed(s, fail_below=0.05, **SIM).cases > 2 * pw.cases_needed(s, **SIM).cases
    with pytest.raises(ValueError, match="larger than --fail-below"):
        pw.cases_needed(s, fail_below=0.1, **SIM)


@pytest.mark.parametrize("kw,msg", [
    (dict(baseline=1.0, drop=0.1, repeats=1, icc=0.5), "baseline"),
    (dict(baseline=0.0, drop=0.0, repeats=1, icc=0.5), "baseline"),
    (dict(baseline=0.5, drop=0.6, repeats=1, icc=0.5), "drop"),
    (dict(baseline=0.5, drop=-0.1, repeats=1, icc=0.5), "drop"),
    (dict(baseline=0.5, drop=0.1, repeats=0, icc=0.5), "repeats"),
    (dict(baseline=0.5, drop=0.1, repeats=2, icc=1.5), "icc"),
])
def test_bad_scenarios_are_refused(kw, msg):
    with pytest.raises(ValueError, match=msg):
        pw.Scenario(**kw)


def test_cli_search_and_fixed_size(capsys):
    assert main(["power", "--baseline", "0.8", "--drop", "0.15", "--repeats", "1,2", "--sims", "60", "--resamples", "200"]) == 0
    out = capsys.readouterr().out
    assert "cases needed for 80% power" in out and out.count("\n") == 4
    assert main(["power", "--baseline", "0.8", "--drop", "0.15", "--cases", "100", "--sims", "60", "--resamples", "200"]) == 0
    assert "false alarm" in capsys.readouterr().out


def test_cli_errors_exit_2(capsys):
    assert main(["power", "--baseline", "0.8", "--drop", "0.9"]) == 2
    assert main(["power", "--baseline", "0.8", "--drop", "0.1", "--repeats", "x"]) == 2
    assert main(["power", "--baseline", "0.8", "--drop", "0.1", "--power", "0.2"]) == 2
    assert "error:" in capsys.readouterr().err
