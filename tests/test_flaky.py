import asyncio
import random
import textwrap

import pytest

from promptcheck.cases import load
from promptcheck.cli import main
from promptcheck.flaky import estimate_icc, icc_from_counts, job_outcomes, stability, wilson
from promptcheck.graders import grade_results
from promptcheck.power import Scenario, case_probability
from promptcheck.providers import FakeProvider
from promptcheck.runner import RunConfig, run_suite
from promptcheck.store import Store


def test_wilson_known_values_and_edges():
    lo, hi = wilson(5, 10)                      # textbook: about [0.237, 0.763]
    assert (round(lo, 3), round(hi, 3)) == (0.237, 0.763)
    lo, hi = wilson(0, 5)
    assert lo == 0.0 and 0.4 < hi < 0.5         # "0 of 5" still leaves room for a 43% pass rate
    assert wilson(5, 5)[1] == 1.0
    for bad in ((1, 0), (-1, 3), (4, 3)):
        with pytest.raises(ValueError):
            wilson(*bad)


def test_flagging():
    rows = {r.case_id: r for r in stability({"a": [True] * 4, "b": [False] * 4, "c": [True, False, True], "d": [True]})}
    assert [k for k, r in rows.items() if r.flaky] == ["c"]
    assert rows["c"].rate == pytest.approx(2 / 3) and rows["c"].low < 2 / 3 < rows["c"].high


def test_icc_extremes():
    assert icc_from_counts([5, 0, 5, 0], [5] * 4) == pytest.approx(1.0)       # repeats always agree
    assert icc_from_counts([3, 3, 3, 3], [5] * 4) < 0                        # identical rates: no between-case variance
    assert icc_from_counts([5, 5, 5], [5] * 3) is None                        # no variation at all
    assert icc_from_counts([1], [5]) is None and icc_from_counts([1, 0], [1, 1]) is None


def test_icc_unbalanced_matches_balanced_formula_when_sizes_equal():
    # hand computation for [4, 1, 3] of 5: grand .5333, MSB = 5*sum((p-g)^2)/2, MSW = sum(k(1-k/r))/(N-n)
    k, r = [4, 1, 3], [5, 5, 5]
    grand = 8 / 15
    msb = 5 * sum((x / 5 - grand) ** 2 for x in k) / 2
    msw = sum(x * (1 - x / 5) for x in k) / 12
    assert icc_from_counts(k, r) == pytest.approx((msb - msw) / (msb + 4 * msw))


@pytest.mark.parametrize("icc", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("repeats", [2, 5])
def test_icc_recovers_the_generating_value(icc, repeats):
    """Data from the same generative model as `power`; 400 cases; the estimate must land near the truth and its
    interval must be wide enough to contain it."""
    rng = random.Random(f"{icc}/{repeats}")
    s = Scenario(0.7, 0.0, repeats, icc)
    out = {}
    for i in range(400):
        p = case_probability(s, rng)
        out[str(i)] = [rng.random() < p for _ in range(repeats)]
    est = estimate_icc(out)
    assert abs(est.value - icc) < 0.1
    assert est.low <= icc <= est.high


def test_icc_undefined_and_degenerate_inputs():
    assert estimate_icc({"a": [True, False]}) is None                         # one case
    assert estimate_icc({"a": [True, True], "b": [True, True]}) is None       # no variation
    assert estimate_icc({"a": [True], "b": [False]}) is None                  # no repeats


def test_icc_is_clipped_but_raw_is_kept():
    out = {str(i): [True, False] for i in range(10)}                          # every case identical and mixed
    est = estimate_icc(out)
    assert est.raw < 0 and est.value == 0.0


# ---- from a stored run ----

def _stored_run(tmp_path, pass_counts, repeats):
    """Case ci passes on its first pass_counts[i] repeats (the fake answers by sample number)."""
    lines = "\n".join(f"  - {{id: c{i}, vars: {{n: {n}}}, repeat: {repeats}, expect: [{{type: regex, pattern: PASS}}]}}"
                      for i, n in enumerate(pass_counts))
    f = tmp_path / "s.yaml"
    f.write_text("name: s\nmodel: fake\nprompt: '{{n}}'\ncases:\n" + lines + "\n")
    suite = load(str(f))
    limit = {f"{n}": n for n in pass_counts}

    def responder(req):
        return "PASS" if req.sample < int(req.prompt) else "no"
    results = asyncio.run(run_suite(suite, FakeProvider(responder), RunConfig()))
    grades = grade_results(suite, results, {})
    db = str(tmp_path / "d.db")
    with Store(db) as st:
        rid = st.start_run("s", "fake", suite.prompt, RunConfig())
        st.finish_run(rid, results)
        st.save_grades(rid, grades)
    return db, rid


def test_job_outcomes_counts_errors_as_failures(tmp_path):
    db, rid = _stored_run(tmp_path, [5, 0, 2], 5)
    with Store(db) as st:
        out = job_outcomes(st.results(rid), st.grades(rid))
    assert [sum(v) for v in out.values()] == [5, 0, 2]


def test_cli_flaky_report(tmp_path, capsys):
    db, rid = _stored_run(tmp_path, [5, 0, 2, 4, 5, 0], 5)
    assert main(["flaky", str(rid), "--db", db]) == 0
    out = capsys.readouterr().out
    assert "c2\t2/5 passed" in out and "c3\t4/5 passed" in out and "FLAKY" in out
    assert "c0" not in out
    assert "2 of 6 repeated cases disagreed" in out and "ICC" in out and "only 6 repeated cases" in out
    assert main(["flaky", str(rid), "--db", db, "--all"]) == 0
    assert "c0\t5/5" in capsys.readouterr().out
    assert main(["flaky", str(rid), "--db", db, "--max-flaky", "0.2"]) == 1
    assert main(["flaky", str(rid), "--db", db, "--max-flaky", "0.5"]) == 0


def test_cli_flaky_errors(tmp_path, capsys):
    db, rid = _stored_run(tmp_path, [1, 0], 1)
    assert main(["flaky", str(rid), "--db", db]) == 2
    assert "no case with two or more repeats" in capsys.readouterr().err
    assert main(["flaky", "999", "--db", db]) == 2
    assert "no run with id 999" in capsys.readouterr().err


def test_cli_all_cases_agree_reports_undefined_icc(tmp_path, capsys):
    db, rid = _stored_run(tmp_path, [3, 3, 0], 3)
    assert main(["flaky", str(rid), "--db", db]) == 0
    out = capsys.readouterr().out
    assert "0 of 3 repeated cases disagreed" in out
    assert "ICC" in out
