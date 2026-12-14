import random
import statistics

import pytest

from promptcheck.cli import main
from promptcheck.compare import bootstrap_ci, case_scores, compare
from promptcheck.graders import JobGrade
from promptcheck.runner import RunResult


def res(case, repeat=0, error=None):
    return RunResult(case, repeat, None if error else "x", error, 1, 0.0)


def grade(case, repeat, passed):
    return JobGrade(case, repeat, 0, "exact", passed, "")


# --- bootstrap against known distributions ---------------------------------

def test_constant_sample_gives_point_interval():
    assert bootstrap_ci([0.25] * 10, resamples=200) == (0.25, 0.25)


def test_single_value_is_degenerate():
    assert bootstrap_ci([1.0], resamples=200) == (1.0, 1.0)


def test_width_matches_normal_theory_for_normal_data():
    # For N(0, 1) data the 95% interval for the mean has half-width ~ 1.96 / sqrt(n).
    rng = random.Random(1)
    xs = [rng.gauss(0, 1) for _ in range(400)]
    lo, hi = bootstrap_ci(xs, resamples=4000, seed=2)
    expected = 2 * 1.96 * statistics.stdev(xs) / 400 ** 0.5
    assert (hi - lo) == pytest.approx(expected, rel=0.1)
    assert lo < statistics.fmean(xs) < hi


def test_two_point_distribution_matches_binomial_theory():
    # Half +1, half 0: mean 0.5, sd 0.5, so half-width ~ 1.96 * 0.5 / sqrt(100).
    lo, hi = bootstrap_ci([1.0, 0.0] * 50, resamples=4000, seed=3)
    assert (lo + hi) / 2 == pytest.approx(0.5, abs=0.01)
    assert (hi - lo) / 2 == pytest.approx(1.96 * 0.5 / 10, rel=0.1)


def test_coverage_of_true_mean_is_near_nominal():
    # Draw many samples from N(0, 1); the 95% interval should contain 0 about 95%
    # of the time (percentile bootstrap undercovers slightly at n=30).
    rng = random.Random(7)
    hits = 0
    trials = 300
    for t in range(trials):
        xs = [rng.gauss(0, 1) for _ in range(30)]
        lo, hi = bootstrap_ci(xs, resamples=400, seed=t)
        hits += lo <= 0 <= hi
    assert 0.90 <= hits / trials <= 0.99


def test_lower_confidence_gives_narrower_interval():
    rng = random.Random(4)
    xs = [rng.gauss(0, 1) for _ in range(50)]
    lo90, hi90 = bootstrap_ci(xs, 0.90, 2000)
    lo99, hi99 = bootstrap_ci(xs, 0.99, 2000)
    assert hi90 - lo90 < hi99 - lo99


def test_same_seed_same_answer_and_different_seed_differs():
    xs = [0.0, 1.0, 0.5, -0.5, 1.0, 0.0, 0.25]
    assert bootstrap_ci(xs, seed=5) == bootstrap_ci(xs, seed=5)
    assert bootstrap_ci(xs, seed=5) != bootstrap_ci(xs, seed=6)


@pytest.mark.parametrize("kwargs", [{"values": []}, {"values": [1.0], "confidence": 1.0},
                                    {"values": [1.0], "confidence": 0.0}, {"values": [1.0], "resamples": 5}])
def test_bad_arguments_rejected(kwargs):
    with pytest.raises(ValueError):
        bootstrap_ci(**kwargs)


# --- scores and pairing -----------------------------------------------------

def test_case_scores_count_failures_and_errors():
    results = [res("a", 0), res("a", 1), res("a", 2), res("b", 0, error="boom")]
    grades = [grade("a", 0, True), grade("a", 1, False), grade("a", 2, True)]
    assert case_scores(results, grades) == {"a": pytest.approx(2 / 3), "b": 0.0}


def test_job_with_one_failing_check_fails():
    results = [res("a")]
    grades = [grade("a", 0, True), JobGrade("a", 0, 1, "regex", False, "no")]
    assert case_scores(results, grades) == {"a": 0.0}


def test_compare_classifies_and_lists_unpaired_cases():
    a = {"x": 1.0, "y": 0.0, "z": 0.5, "only_a": 1.0}
    b = {"x": 0.0, "y": 1.0, "z": 0.5, "only_b": 1.0}
    c = compare(a, b, resamples=200)
    status = {r.case_id: r.status for r in c.cases}
    assert status == {"x": "regressed", "y": "improved", "z": "unchanged"}
    assert c.only_in_a == ["only_a"] and c.only_in_b == ["only_b"]
    assert c.mean_delta == 0.0 and not c.significant


def test_clear_improvement_is_significant():
    a = {f"c{i}": 0.0 for i in range(20)}
    b = {f"c{i}": 1.0 for i in range(20)}
    c = compare(a, b, resamples=200)
    assert c.mean_delta == 1.0 and c.significant and c.ci_low == 1.0


def test_one_regression_among_many_is_not_significant():
    a = {f"c{i}": 1.0 for i in range(20)}
    b = dict(a, c0=0.0)
    c = compare(a, b, resamples=2000)
    assert c.count("regressed") == 1 and c.ci_low < 0 <= c.ci_high  # interval includes zero


def test_no_common_cases_is_an_error():
    with pytest.raises(ValueError, match="no case ids in common"):
        compare({"a": 1.0}, {"b": 1.0})


# --- command line -----------------------------------------------------------

CASES = """name: s
model: fake
prompt: "%s {{w}}"
cases:
  - id: one
    vars: {w: hi}
    expect: [{type: regex, pattern: "hi"}]
  - id: two
    vars: {w: yo}
    expect: [{type: regex, pattern: "^echo: Say"}]
  - {id: three, vars: {w: a}, expect: [{type: regex, pattern: "^echo: Say"}]}
  - {id: four, vars: {w: b}, expect: [{type: regex, pattern: "^echo: Say"}]}
  - {id: five, vars: {w: c}, expect: [{type: regex, pattern: "^echo: Say"}]}
"""


def run_cli(tmp_path, name, verb):
    f = tmp_path / f"{name}.yaml"
    f.write_text(CASES % verb)
    main(["run", str(f), "--db", str(tmp_path / "db.sqlite")])


def test_cli_compare_reports_regression_and_exit_code(tmp_path, capsys):
    run_cli(tmp_path, "a", "Say")
    run_cli(tmp_path, "b", "Tell")
    capsys.readouterr()
    db = str(tmp_path / "db.sqlite")
    assert main(["compare", "1", "2", "--db", db, "--resamples", "200"]) == 0
    out = capsys.readouterr().out
    assert "two\tregressed\t1.00 -> 0.00" in out and "one" not in out.split("paired")[0]
    assert "4 regressed, 1 unchanged" in out and "-0.800" in out
    assert main(["compare", "1", "2", "--db", db, "--resamples", "200", "--fail-below", "0.2"]) == 1
    assert main(["compare", "2", "1", "--db", db, "--resamples", "200", "--fail-below", "0.2"]) == 0


def test_cli_compare_unknown_run(tmp_path, capsys):
    run_cli(tmp_path, "a", "Say")
    capsys.readouterr()
    assert main(["compare", "1", "9", "--db", str(tmp_path / "db.sqlite")]) == 2
    assert "no run with id 9" in capsys.readouterr().err
