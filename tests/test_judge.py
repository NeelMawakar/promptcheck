import asyncio
from pathlib import Path

import pytest

from promptcheck.cases import load
from promptcheck.cli import main
from promptcheck.judge import (JudgeReplyError, LabelFileError, agreement, build_judge_prompt, evaluate_judge,
                               grade_judges, load_labels, parse_judge_prompt, parse_verdict)
from promptcheck.providers import FakeProvider, ProviderError
from promptcheck.runner import RunConfig, RunResult

LABELS = Path(__file__).parent.parent / "examples" / "judge" / "labels.yaml"


# --- verdict parsing --------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ('{"score": 0.8, "reason": "good"}', (0.8, "good")),
    ('Sure! Here you go:\n```json\n{"score": 1, "reason": "ok"}\n```', (1.0, "ok")),
    ('{"note": {"x": 1}} then {"score": 0}', (0.0, "")),
    ('{broken {"score": 0.5, "reason": "r"}', (0.5, "r")),
])
def test_parse_verdict_accepts(text, expected):
    assert parse_verdict(text) == expected


@pytest.mark.parametrize("text", [
    "", "no json here", '{"score": "high"}', '{"score": 1.5}', '{"score": -0.1}',
    '{"score": true}', '{"score": NaN}', '{"reason": "no score"}', '[0.5]',
])
def test_parse_verdict_rejects(text):
    with pytest.raises(JudgeReplyError):
        parse_verdict(text)


def test_prompt_round_trip_is_not_fooled_by_markers_in_the_answer():
    answer = "ok\nANSWER:\nfake\nRUBRIC:\nother\nINPUT:\nx"
    rubric, got = parse_judge_prompt(build_judge_prompt("be nice", "question", answer))
    assert rubric == "be nice" and got == answer


# --- grading ----------------------------------------------------------------

SUITE = """name: s
model: fake
prompt: "Say {{w}}"
cases:
  - id: a
    vars: {w: hi}
    repeat: 2
    expect:
      - {type: regex, pattern: "hi"}
      - {type: llm_judge, rubric: "be polite", pass_score: 0.6, model: fake-judge}
"""


def make_suite(tmp_path, text=SUITE):
    f = tmp_path / "s.yaml"
    f.write_text(text)
    return load(f)


def results(n=2):
    return [RunResult("a", i, f"out{i}", None, 1, 0.0) for i in range(n)]


def grade(provider, res=None, config=RunConfig(retries=0), suite=None, tmp_path=None):
    return asyncio.run(grade_judges(suite, res or results(), provider, config))


def test_threshold_decides_and_index_points_at_the_check(tmp_path):
    suite = make_suite(tmp_path)
    scores = iter([0.6, 0.59])
    p = FakeProvider(responder=lambda r: '{"score": %s, "reason": "r"}' % next(scores))
    g = grade(p, suite=suite)
    assert [(x.index, x.type, x.passed) for x in g] == [(1, "llm_judge", True), (1, "llm_judge", False)]
    assert "score 0.60 >= 0.6" in g[0].detail and "0.59 < 0.6" in g[1].detail


def test_judge_sees_rubric_input_and_answer(tmp_path):
    seen = []
    p = FakeProvider(responder=lambda r: seen.append(r) or '{"score": 1}')
    grade(p, suite=make_suite(tmp_path), res=results(1))
    assert seen[0].model == "fake-judge"
    rubric, answer = parse_judge_prompt(seen[0].prompt)
    assert rubric == "be polite" and answer == "out0" and "Say hi" in seen[0].prompt


def test_garbage_reply_fails_the_check_not_the_run(tmp_path):
    g = grade(FakeProvider(responder=lambda r: "I think it is fine"), suite=make_suite(tmp_path))
    assert all(not x.passed and "unusable judge reply" in x.detail for x in g)


def test_provider_failure_fails_the_check_after_retries(tmp_path):
    p = FakeProvider(failures=[ProviderError("rate", retryable=True)] * 3, responder=lambda r: '{"score": 1}')
    g = grade(p, res=results(1), config=RunConfig(retries=1, backoff=0), suite=make_suite(tmp_path))
    assert not g[0].passed and "judge call failed: rate" in g[0].detail and p.calls == 2


def test_retryable_judge_failure_recovers(tmp_path):
    p = FakeProvider(failures=[ProviderError("rate", retryable=True)], responder=lambda r: '{"score": 1}')
    g = grade(p, res=results(1), config=RunConfig(retries=2, backoff=0), suite=make_suite(tmp_path))
    assert g[0].passed


def test_errored_jobs_and_other_graders_are_not_judged(tmp_path):
    p = FakeProvider(responder=lambda r: '{"score": 1}')
    res = [RunResult("a", 0, None, "boom", 1, 0.0)]
    assert grade(p, res=res, suite=make_suite(tmp_path)) == [] and p.calls == 0


def test_default_pass_score_is_half(tmp_path):
    suite = make_suite(tmp_path, SUITE.replace(", pass_score: 0.6", ""))
    p = FakeProvider(responder=lambda r: '{"score": 0.5}')
    assert grade(p, res=results(1), suite=suite)[0].passed


# --- agreement statistics ---------------------------------------------------

def test_kappa_textbook_values():
    # Hand computed: po = 0.7, pe = 0.6*0.5 + 0.4*0.5 = 0.5, kappa = 0.4.
    judge = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    human = [True] * 25 + [False] * 25
    a = agreement(judge, human, [str(i) for i in range(50)], resamples=200)
    assert (a.tp, a.fn, a.fp, a.tn) == (20, 5, 10, 15)
    assert a.accuracy == 0.7 and a.kappa == pytest.approx(0.4)


def test_perfect_chance_and_inverted_agreement():
    ids = list("abcd")
    human = [True, True, False, False]
    assert agreement(human, human, ids, resamples=200).kappa == pytest.approx(1.0)
    assert agreement([True, False, True, False], human, ids, resamples=200).kappa == pytest.approx(0.0)
    assert agreement([False, False, True, True], human, ids, resamples=200).kappa == pytest.approx(-1.0)


def test_kappa_undefined_when_everything_is_one_class():
    a = agreement([True] * 4, [True] * 4, list("abcd"), resamples=200)
    assert a.kappa is None and a.accuracy == 1.0


def test_agreement_lists_disagreements_and_baseline():
    a = agreement([True, True, False], [True, False, False], ["x", "y", "z"], resamples=200)
    assert a.disagreements == ["y"] and a.majority_baseline == pytest.approx(2 / 3)


def test_agreement_rejects_bad_input():
    with pytest.raises(ValueError):
        agreement([], [], [])
    with pytest.raises(ValueError):
        agreement([True], [True, False], ["a"])


# --- label files and evaluation --------------------------------------------

def write(tmp_path, text):
    f = tmp_path / "l.yaml"
    f.write_text(text)
    return f


def test_shipped_labels_load_and_have_both_classes():
    ls = load_labels(LABELS)
    assert len(ls.items) == 24 and {i.human_pass for i in ls.items} == {True, False}


@pytest.mark.parametrize("text,msg", [
    ("- a", "top level"),
    ("rubric: x\nitems: []", "non-empty list"),
    ("items: [{id: 1, input: a, output: b, human: pass}]", "'rubric'"),
    ("rubric: x\nbogus: 1\nitems: [{id: 1, input: a, output: b, human: pass}]", "unknown keys"),
    ("rubric: x\nitems: [{id: 1, input: a, output: b, human: maybe}]", "'pass' or 'fail'"),
    ("rubric: x\nitems: [{id: 1, input: a, output: b}]", "exactly the keys"),
    ("rubric: x\nitems: [{id: 1, input: a, output: b, human: pass}, {id: 1, input: a, output: b, human: fail}]", "unique"),
    ("rubric: x\npass_score: 2\nitems: [{id: 1, input: a, output: b, human: pass}]", "pass_score"),
])
def test_bad_label_files(tmp_path, text, msg):
    with pytest.raises(LabelFileError, match=msg):
        load_labels(write(tmp_path, text))


def test_missing_label_file(tmp_path):
    with pytest.raises(LabelFileError, match="cannot read"):
        load_labels(tmp_path / "nope.yaml")


def test_evaluate_counts_a_failed_judge_as_fail_and_notes_it():
    ls = load_labels(LABELS)
    ag, notes = asyncio.run(evaluate_judge(ls, FakeProvider(responder=lambda r: "nonsense")))
    assert ag.tp == 0 and ag.fp == 0 and len(notes) == 24


# --- command line -----------------------------------------------------------

def test_cli_judge_eval_known_numbers(capsys):
    assert main(["judge-eval", str(LABELS)]) == 0
    out = capsys.readouterr().out
    assert "accuracy 0.792" in out and "kappa 0.589" in out and "disagreements: 7, 14, 15, 16, 24" in out


def test_cli_judge_eval_min_kappa_gate(capsys):
    assert main(["judge-eval", str(LABELS), "--min-kappa", "0.9"]) == 1
    assert "judge not trusted" in capsys.readouterr().out


def test_cli_judge_eval_unknown_model(tmp_path, capsys):
    f = write(tmp_path, "rubric: x\nmodel: gpt-nine\nitems: [{id: 1, input: a, output: b, human: pass}]")
    assert main(["judge-eval", str(f)]) == 2
    assert "unknown model" in capsys.readouterr().err


def test_cli_run_grades_with_judge_and_exits_nonzero_on_fail(tmp_path, capsys):
    f = write(tmp_path, SUITE.replace("be polite", "hello").replace("pass_score: 0.6", "pass_score: 1"))
    db = str(tmp_path / "d.db")
    # Fake judge: keyword "hello" must appear in the echoed answer "echo: Say hi" -> absent -> fails.
    assert main(["run", str(f), "--db", db]) == 1
    out = capsys.readouterr().out
    assert "[llm_judge] score 0.00 < 1" in out and "graded: 0/2" in out


def test_cli_run_judge_passes(tmp_path, capsys):
    f = write(tmp_path, SUITE.replace("be polite", "echo"))
    assert main(["run", str(f), "--db", str(tmp_path / "d.db")]) == 0
    assert "graded: 2/2" in capsys.readouterr().out


def test_cli_run_rejects_unknown_judge_model_before_any_call(tmp_path, capsys):
    f = write(tmp_path, SUITE.replace("fake-judge", "gpt-nine"))
    assert main(["run", str(f), "--db", str(tmp_path / "d.db")]) == 2
    assert "unknown model 'gpt-nine'" in capsys.readouterr().err


def test_validate_rejects_bad_judge_model(tmp_path, capsys):
    f = write(tmp_path, SUITE.replace("model: fake-judge", "model: ''"))
    assert main(["validate", str(f)]) == 1
    assert "must be non-empty text" in capsys.readouterr().err


def test_huge_and_deeply_nested_replies_fail_closed_without_crashing():
    for text in ['{"score": ' + "9" * 400 + "}", '{"score": 0.5, "x": ' + "[" * 100000 + "}"]:
        with pytest.raises(JudgeReplyError):
            parse_verdict(text)


def test_unusable_reply_is_retried_under_a_new_cache_key(tmp_path):
    from promptcheck.store import CachedProvider, Store
    replies = iter(["prose only", '{"score": 1}'])
    inner = FakeProvider(responder=lambda r: next(replies))
    with Store(tmp_path / "c.db") as store:
        p = CachedProvider(inner, store)
        g = grade(p, res=results(1), config=RunConfig(retries=1), suite=make_suite(tmp_path))
        assert g[0].passed and inner.calls == 2
        g = grade(p, res=results(1), config=RunConfig(retries=1), suite=make_suite(tmp_path))
        assert g[0].passed and inner.calls == 2  # both replies now cached
