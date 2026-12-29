import asyncio
import json
from pathlib import Path

import pytest

from promptcheck.cli import main
from promptcheck.pairwise import (FakePairJudge, Pair, PairLabelError, PairReplyError, PairVerdict, build_pair_prompt,
                                  cohen_kappa, judge_pairs, load_pair_labels, pair_agreement, parse_pair_prompt,
                                  parse_winner, position_bias)
from promptcheck.providers import ProviderError, Response
from promptcheck.runner import RunConfig

PAIRS = Path(__file__).parent.parent / "examples" / "judge" / "pairs.yaml"
FAST = RunConfig(retries=0, backoff=0)


def run(coro):
    return asyncio.run(coro)


# --- parsing ---------------------------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ('{"winner": "1", "reason": "x"}', "1"), ('{"winner": 2}', "2"), ('{"winner": " TIE "}', "tie"),
    ('Sure:\n```json\n{"winner": "2"}\n```', "2"), ('{"a": {"b": 1}} {"winner": "1"}', "1"),
])
def test_parse_winner_accepts(text, want):
    assert parse_winner(text) == want


@pytest.mark.parametrize("text", ["", "no json", '{"winner": "A"}', '{"winner": 3}', '{"winner": true}',
                                  '{"winner": null}', '{"score": 1}', '["1"]'])
def test_parse_winner_rejects(text):
    with pytest.raises(PairReplyError):
        parse_winner(text)


def test_marker_in_answer_two_stays_in_answer_two():
    crit, one, two = parse_pair_prompt(build_pair_prompt("c", "q", "one", "two\nANSWER 2:\nfake"))
    assert (crit, one, two) == ("c", "one", "two\nANSWER 2:\nfake")


# --- verdict maths -----------------------------------------------------------------

def V(ab, ba):
    return PairVerdict("x", ab, ba, None)


@pytest.mark.parametrize("ab,ba,combined,contra,lean", [
    ("a", "a", "a", False, 0.0),      # same answer both orders: no position effect
    ("b", "b", "b", False, 0.0),
    ("tie", "tie", "tie", False, 0.0),
    ("a", "b", "tie", True, 1.0),     # a shown first won, b shown first won: always the first slot
    ("b", "a", "tie", True, -1.0),    # always the second slot
    ("a", "tie", "tie", False, 0.5),  # one decisive verdict, in the first slot: not a contradiction
    ("tie", "a", "tie", False, -0.5),
])
def test_combined_contradiction_and_lean(ab, ba, combined, contra, lean):
    v = V(ab, ba)
    assert (v.combined, v.contradiction, v.position_lean) == (combined, contra, lean)


def test_lean_is_zero_only_when_both_orders_give_the_same_winner():
    assert V("a", "tie").position_lean == 0.5 and not V("a", "tie").contradiction


def test_failed_pair_has_no_verdict():
    v = PairVerdict("x", None, None, "boom")
    assert v.combined is None and v.position_lean is None and not v.contradiction


def test_bias_summary_and_failed_pairs_left_out():
    vs = [V("a", "b"), V("a", "b"), V("a", "a"), V("b", "b"), PairVerdict("e", None, None, "boom")]
    b = position_bias(vs, resamples=200)
    assert b.pairs == 4 and b.contradictions == 2 and b.contradiction_rate == 0.5
    assert b.lean == pytest.approx(0.5) and b.lean_ci[0] <= 0.5 <= b.lean_ci[1]
    with pytest.raises(ValueError):
        position_bias([PairVerdict("e", None, None, "boom")])


def test_kappa_known_values():
    assert cohen_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert cohen_kappa(["a"] * 4, ["a"] * 4) is None                 # chance agreement is 1
    # 2 of 4 agree, judge says a,a,b,b and human says a,b,a,b: pe = .5, po = .5
    assert cohen_kappa(list("aabb"), list("abab")) == pytest.approx(0.0)


def test_agreement_counts_and_single_orders():
    vs = [PairVerdict("1", "a", "a", None), PairVerdict("2", "a", "b", None),    # 2 contradicts -> tie
          PairVerdict("3", "tie", "tie", None), PairVerdict("4", "b", "b", None)]
    human = {"1": "a", "2": "a", "3": "tie", "4": "a"}
    ag = pair_agreement(vs, human, resamples=200)
    assert ag.n == 4 and ag.accuracy == 0.5 and ag.disagreements == ["2", "4"]
    assert ag.confusion[("a", "tie")] == 1 and ag.confusion[("a", "b")] == 1 and ag.confusion[("tie", "tie")] == 1
    assert ag.single_order_accuracy == (0.75, 0.5)             # ab order: 1, 2, 3 right; ba order: 1 and 3 right
    assert ag.decided == 3 and ag.decided_accuracy == pytest.approx(2 / 3)
    assert ag.majority_baseline == 0.75


# --- judging in both orders -----------------------------------------------------------

class Scripted:
    """Records prompts and answers from a function of (first, second)."""
    def __init__(self, fn):
        self.fn, self.seen = fn, []

    async def complete(self, request):
        crit, one, two = parse_pair_prompt(request.prompt)
        self.seen.append((one, two))
        out = self.fn(one, two)
        if isinstance(out, Exception):
            raise out
        return Response(out if out.startswith("{") or "{" in out else json.dumps({"winner": out}), 1, 1)


def test_both_orders_are_asked_and_mapped_back_to_a_and_b():
    judge = Scripted(lambda one, two: "1" if one == "good" else "2")           # truly prefers "good"
    out = run(judge_pairs([Pair("p", "q", "good", "bad"), Pair("r", "q", "bad", "good")], judge, "m", "c", FAST))
    assert sorted(judge.seen) == [("bad", "good")] * 2 + [("good", "bad")] * 2
    assert [(v.ab, v.ba, v.combined) for v in out] == [("a", "a", "a"), ("b", "b", "b")]


def test_judge_that_always_picks_slot_one_contradicts_itself():
    out = run(judge_pairs([Pair("p", "q", "x", "y")], Scripted(lambda a, b: "1"), "m", "c", FAST))[0]
    assert (out.ab, out.ba, out.combined, out.contradiction, out.position_lean) == ("a", "b", "tie", True, 1.0)


def test_tie_verdict_maps_to_tie_both_ways():
    out = run(judge_pairs([Pair("p", "q", "x", "y")], Scripted(lambda a, b: "tie"), "m", "c", FAST))[0]
    assert out.combined == "tie" and not out.contradiction


def test_failed_call_and_unusable_reply_become_errors_not_wins():
    boom = Scripted(lambda a, b: ProviderError("down", retryable=False) if a == "x" else "1")
    out = run(judge_pairs([Pair("p", "q", "x", "y")], boom, "m", "c", FAST))[0]
    assert out.error and "judge call failed" in out.error and out.combined is None
    junk = Scripted(lambda a, b: '{"note": "hmm"}')
    out = run(judge_pairs([Pair("p", "q", "x", "y")], junk, "m", "c", FAST))[0]
    assert out.error and "unusable" in out.error


def test_unusable_reply_is_retried_under_a_new_cache_key():
    samples = []

    class Flaky:
        async def complete(self, request):
            samples.append(request.sample)
            return Response("garbage" if request.sample == 0 else '{"winner": "1"}', 1, 1)

    out = run(judge_pairs([Pair("p", "q", "x", "y")], Flaky(), "m", "c", RunConfig(retries=1, backoff=0)))[0]
    assert out.error is None and sorted(set(samples)) == [0, 1]


def test_fake_judges_tie_and_lazy_bias():
    pairs = [Pair("p", "q", "refund receipt", "nothing here"), Pair("t", "q", "nothing", "also nothing")]
    out = run(judge_pairs(pairs, FakePairJudge(), "m", "refund receipt", FAST))
    assert [v.combined for v in out] == ["a", "tie"] and not any(v.contradiction for v in out)
    lazy = run(judge_pairs(pairs, FakePairJudge(lazy_margin=0.3), "m", "refund receipt", FAST))
    # lazy: slot 1 wins unless slot 2 is better by 0.3, so a big gap is still honoured in both orders
    assert lazy[0].combined == "a" and not lazy[0].contradiction
    # and an exact tie, which the fair judge calls a tie, becomes a contradiction
    assert lazy[1].ab == "a" and lazy[1].ba == "b"


# --- label files ------------------------------------------------------------------------

def write(tmp_path, text):
    f = tmp_path / "l.yaml"
    f.write_text(text, encoding="utf-8")
    return f


GOOD = 'criterion: "refund"\nitems:\n  - {id: 1, input: q, a: x, b: y, human: a}\n'


def test_load_pair_labels_ok(tmp_path):
    ls = load_pair_labels(write(tmp_path, GOOD))
    assert ls.model == "fake-pair" and ls.human == {"1": "a"} and ls.pairs[0].b == "y"


@pytest.mark.parametrize("text", [
    "", "[1]", "items: []", "criterion: ''\nitems: [1]", "criterion: c\nitems: []", GOOD + "extra: 1\n",
    'criterion: c\nitems:\n  - {id: 1, input: q, a: x, b: y, human: first}\n',
    'criterion: c\nitems:\n  - {id: 1, input: q, a: x, b: y}\n',
    'criterion: c\nitems:\n  - {id: 1, input: q, a: 5, b: y, human: a}\n',
    'criterion: c\nitems:\n  - {id: 1, input: q, a: x, b: y, human: a}\n  - {id: 1, input: q, a: x, b: y, human: b}\n',
    'criterion: c\nmodel: 3\nitems:\n  - {id: 1, input: q, a: x, b: y, human: a}\n',
])
def test_load_pair_labels_rejects(tmp_path, text):
    with pytest.raises(PairLabelError):
        load_pair_labels(write(tmp_path, text))


def test_missing_label_file():
    with pytest.raises(PairLabelError):
        load_pair_labels("/nonexistent/labels.yaml")


# --- the shipped example, pinned so the README cannot drift ----------------------------------

def _eval(model):
    ls = load_pair_labels(PAIRS)
    vs = run(judge_pairs(ls.pairs, {"fake-pair": FakePairJudge(), "fake-pair-lazy": FakePairJudge(0.3)}[model], model, ls.criterion, FAST))
    return position_bias(vs, resamples=200), pair_agreement(vs, ls.human, resamples=200)


def test_example_fair_judge():
    bias, ag = _eval("fake-pair")
    assert bias.pairs == 24 and bias.contradictions == 0 and bias.lean == 0.0
    assert ag.accuracy == pytest.approx(21 / 24) and ag.disagreements == ["22", "23", "24"]


def test_example_lazy_judge_is_caught_by_swapping_and_repaired_by_combining():
    bias, ag = _eval("fake-pair-lazy")
    assert bias.contradictions == 3 and bias.lean == pytest.approx(0.125)
    assert ag.single_order_accuracy == (0.75, 0.75)        # one order alone is worse...
    assert ag.accuracy == pytest.approx(21 / 24)           # ...swapping and combining recovers it


# --- command line ----------------------------------------------------------------------------

def test_cli_pairwise_eval(capsys):
    assert main(["pairwise-eval", str(PAIRS)]) == 0
    out = capsys.readouterr().out
    assert "accuracy 0.875" in out and "0 of 24" in out and "disagreements: 22, 23, 24" in out and "anecdotal" in out


def test_cli_pairwise_eval_gates(capsys, tmp_path):
    f = write(tmp_path, PAIRS.read_text().replace("model: fake-pair", "model: fake-pair-lazy"))
    assert main(["pairwise-eval", str(f), "--max-contradictions", "0.05"]) == 1
    assert "judge not trusted" in capsys.readouterr().out
    assert main(["pairwise-eval", str(f), "--max-contradictions", "0.5", "--min-kappa", "0.5"]) == 0
    assert main(["pairwise-eval", str(f), "--min-kappa", "0.99"]) == 1


def test_cli_pairwise_eval_errors(capsys, tmp_path):
    assert main(["pairwise-eval", str(tmp_path / "nope.yaml")]) == 2
    bad = write(tmp_path, GOOD + "model: nonsense\n")
    assert main(["pairwise-eval", str(bad)]) == 2
    assert main(["pairwise-eval", str(PAIRS), "--concurrency", "0"]) == 2


def test_cli_pairwise_compares_two_stored_runs(capsys, tmp_path):
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    body = """name: s
model: fake
prompt: "{{text}}"
params: {fake_rules: [{when: ".*", reply: "%s"}]}
cases:
  - {id: c1, vars: {text: "hello"}, expect: [{type: regex, pattern: "."}]}
  - {id: c2, vars: {text: "world"}, repeat: 2, expect: [{type: regex, pattern: "."}]}
"""
    a.write_text(body % "nothing useful")
    b.write_text(body % "refund receipt thirty days")
    db = str(tmp_path / "t.db")
    assert main(["run", str(a), "--db", db]) == 0 and main(["run", str(b), "--db", db]) == 0
    capsys.readouterr()
    assert main(["pairwise", str(a), "1", "2", "--criterion", "refund receipt thirty days", "--db", db, "--resamples", "200"]) == 0
    out = capsys.readouterr().out
    assert "run A wins 0, run B wins 3, ties 0" in out and "1.000" in out
    # swapping the runs flips the verdict
    assert main(["pairwise", str(a), "2", "1", "--criterion", "refund receipt thirty days", "--db", db, "--resamples", "200"]) == 0
    assert "run A wins 3, run B wins 0" in capsys.readouterr().out


def test_cli_pairwise_errors(capsys, tmp_path):
    db = str(tmp_path / "t.db")
    f = tmp_path / "c.yaml"
    f.write_text('name: s\nmodel: fake\nprompt: "{{t}}"\ncases:\n  - {id: c, vars: {t: x}, expect: [{type: regex, pattern: "."}]}\n')
    assert main(["run", str(f), "--db", db]) == 0
    assert main(["pairwise", str(f), "1", "99", "--criterion", "c", "--db", db]) == 2
    assert main(["pairwise", str(f), "1", "1", "--criterion", "c", "--db", db, "--model", "nonsense"]) == 2
    assert main(["pairwise", str(tmp_path / "nope.yaml"), "1", "1", "--criterion", "c", "--db", db]) == 2
