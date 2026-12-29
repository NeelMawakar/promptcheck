import json
import random

import pytest

from promptcheck.cases import load
from promptcheck.cli import main
from promptcheck.logs import (LogError, MinHasher, build_drafts, dedupe, estimate, jaccard, lsh_candidates, luhn_ok,
                              pick_varied, read_log, redact, render_cases, shingles)


# --- redaction -----------------------------------------------------------------------

@pytest.mark.parametrize("text,label,secret", [
    ("write to bob.smith+x@mail.example.co.uk now", "email", "bob.smith"),
    ("see https://shop.example.com/orders?token=abc123", "url", "token=abc123"),
    ("key sk-abcdefghijklmnop1234", "key", "abcdefghijklmnop"),
    ("AKIAIOSFODNN7EXAMPLE leaked", "key", "IOSFODNN7"),
    ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc-def_ghi", "key", "eyJzdWIi"),
    ("blob 9f8e7d6c5b4a39281706f5e4d3c2b1a09f8e", "secret", "9f8e7d6c5b4a"),
    ("card 4111 1111 1111 1111 please", "card", "4111"),
    ("card 4111-1111-1111-1111", "card", "4111"),
    ("ssn 123-45-6789", "ssn", "123-45"),
    ("iban GB82 WEST 1234 5698 7654 32", "iban", "WEST 1234"),
    ("from 192.168.10.44 today", "ipv4", "192.168"),
    ("host 2001:0db8:0000:0000:0000:ff00:0042:8329", "ipv6", "0db8"),
    ("call +44 20 7946 0958", "phone", "7946"),
    ("call (415) 555-0132", "phone", "555-0132"),
    ("My name is Ana Maria Lopez and I", "name", "Lopez"),
])
def test_redact_finds_and_hides(text, label, secret):
    out, counts = redact(text)
    assert secret not in out and counts.get(label, 0) >= 1
    assert all(isinstance(v, int) for v in counts.values())  # counts only, never the values


def test_card_needs_a_valid_checksum_and_phone_needs_enough_digits():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112") and not luhn_ok("123")
    out, counts = redact("order 4111 1111 1111 1113 shipped")   # fails Luhn: not a card (it is long enough to be a phone number)
    assert "card" not in counts
    assert redact("room 12 3456")[0] == "room 12 3456"           # too few digits for a phone number
    assert redact("version 1.2.3 on 2026-12-29")[0] == "version 1.2.3 on 2026-12-29"


def test_name_rule_is_scoped_and_leaves_ordinary_text_alone():
    assert redact("my name is a problem here")[0] == "my name is a problem here"
    assert redact("MY NAME IS Ana Lopez")[0] == "MY NAME IS [NAME]"
    assert redact("nothing personal in this sentence")[1] == {}


def test_redaction_is_idempotent():
    once, _ = redact("mail a@b.co or 415 555 0132, my name is Ana Lopez")
    assert redact(once)[0] == once


# --- MinHash and LSH ---------------------------------------------------------------------

def test_shingles_and_jaccard():
    assert shingles("") == set() and len(shingles("one")) == 1
    assert shingles("The Cat sat on 12 mats") == shingles("the cat SAT on 99 mats")      # case and digit runs ignored
    a, b = shingles("a b c d e f"), shingles("a b c d e g")
    assert jaccard(a, b) == pytest.approx(3 / 5) and jaccard(set(), set()) == 1.0


def test_minhash_estimate_tracks_exact_jaccard():
    rng = random.Random(7)
    mh = MinHasher(256, seed=1)
    for overlap in (0.0, 0.3, 0.6, 0.9, 1.0):
        shared = {rng.randrange(10**9) for _ in range(int(400 * overlap))}
        a = shared | {rng.randrange(10**9) for _ in range(400 - len(shared))}
        b = shared | {rng.randrange(10**9) for _ in range(400 - len(shared))}
        # standard error is sqrt(s(1-s)/256) <= 0.031: allow 4 sigma
        assert abs(estimate(mh.signature(a), mh.signature(b)) - jaccard(a, b)) < 0.125


def test_lsh_recall_and_false_candidates():
    rng = random.Random(3)
    mh = MinHasher(128, seed=0)

    def pair(sim, size=200):
        shared = [rng.randrange(10**12) for _ in range(int(size * 2 * sim / (1 + sim)))]
        rest = size - len(shared)
        return set(shared) | {rng.randrange(10**12) for _ in range(rest)}, set(shared) | {rng.randrange(10**12) for _ in range(rest)}

    hits = lows = 0
    for _ in range(100):
        a, b = pair(0.85)
        hits += (0, 1) in lsh_candidates([mh.signature(a), mh.signature(b)], 32)
        a, b = pair(0.2)
        lows += (0, 1) in lsh_candidates([mh.signature(a), mh.signature(b)], 32)
    # 32 bands of 4 rows: P(candidate) = 1 - (1 - s^4)^32 = 0.99999 at 0.85 and about 0.05 at 0.2
    assert hits >= 97 and lows <= 15


def test_lsh_needs_bands_that_divide_the_signature():
    with pytest.raises(ValueError):
        lsh_candidates([(1,) * 10, (1,) * 10], 3)


def test_dedupe_groups_near_duplicates_and_keeps_distinct_ones():
    mh = MinHasher(128, 0)
    texts = ["how do I reset my password for the account please", "how do I reset my password for the account please!",
             "what are the opening hours of the shop on sunday", "How do I reset my password for the account please",
             "what are the opening hours of the shop on sunday"]
    cl = dedupe([mh.signature(shingles(t)) for t in texts], 0.8)
    assert [c.members for c in cl] == [[0, 1, 3], [2, 4]]


def test_dedupe_does_not_chain_through_members():
    # 1 is close to 0, 2 is close to 1 but not to 0: 2 must start its own cluster
    sigs = [(1, 1, 1, 1, 1, 1, 1, 1), (1, 1, 1, 1, 1, 1, 9, 9), (1, 1, 1, 1, 9, 9, 9, 9)]
    cl = dedupe(sigs, 0.7, bands=8)
    assert [c.members for c in cl] == [[0, 1], [2]]


def test_dedupe_edges():
    assert dedupe([], 0.8) == []
    assert [c.members for c in dedupe([(5,) * 8], 0.8, bands=8)] == [[0]]
    with pytest.raises(ValueError):
        dedupe([(1,) * 8], 0.0)
    with pytest.raises(ValueError):
        dedupe([(1,) * 8], 1.5)


def test_dedupe_threshold_one_means_identical_signatures_only():
    mh = MinHasher(128, 0)
    sigs = [mh.signature(shingles(t)) for t in ("alpha beta gamma delta", "alpha beta gamma delta", "alpha beta gamma epsilon")]
    assert [c.members for c in dedupe(sigs, 1.0)] == [[0, 1], [2]]


# --- varied sample -----------------------------------------------------------------------------

def test_pick_varied_takes_one_from_each_group_before_a_second_from_any():
    mh = MinHasher(128, 0)
    groups = ["refund order receipt thirty days policy", "refund order receipt thirty days rules",
              "translate good morning into french please", "translate good morning into french now",
              "export my data to a csv file today", "export my data to a csv file tonight"]
    sigs = [mh.signature(shingles(t)) for t in groups]
    picked = pick_varied(sigs, list(range(6)), 3, seed=2)
    assert sorted(i // 2 for i in picked) == [0, 1, 2]


def test_pick_varied_is_deterministic_and_bounded():
    mh = MinHasher(64, 0)
    sigs = [mh.signature(shingles(f"request number {i} about topic {i * 7}")) for i in range(10)]
    a = pick_varied(sigs, list(range(10)), 4, seed=5)
    assert a == pick_varied(sigs, list(range(10)), 4, seed=5) and len(set(a)) == 4
    assert sorted(pick_varied(sigs, list(range(10)), 99, seed=5)) == list(range(10))
    assert pick_varied(sigs, [], 3) == [] and pick_varied(sigs, [1], 0) == []
    with pytest.raises(ValueError):
        pick_varied(sigs, [1], -1)


# --- reading logs -----------------------------------------------------------------------------------

def write_log(tmp_path, lines):
    f = tmp_path / "log.jsonl"
    f.write_text("\n".join(l if isinstance(l, str) else json.dumps(l) for l in lines) + "\n", encoding="utf-8")
    return f


def test_read_log_counts_what_it_skips(tmp_path):
    f = write_log(tmp_path, [{"input": " hello "}, "not json", "", "[1, 2]", {"other": "x"}, {"input": 5}, {"input": "  "},
                             {"input": "x" * 50}, {"input": "héllo wörld"}])
    items, rep = read_log(f, max_chars=20)
    assert [t for t, _ in items] == ["hello", "héllo wörld"]
    assert rep.lines == 8 and rep.used == 2
    assert rep.skipped == {"not JSON": 1, "no text field 'input'": 3, "empty": 1, "longer than 20 characters": 1}


def test_read_log_output_field_and_custom_field(tmp_path):
    f = write_log(tmp_path, [{"q": "a", "a": " yes "}, {"q": "b", "a": 3}])
    items, _ = read_log(f, "q", "a")
    assert items == [("a", "yes"), ("b", None)]


def test_read_log_errors(tmp_path):
    with pytest.raises(LogError, match="cannot read"):
        read_log(tmp_path / "nope.jsonl")
    with pytest.raises(LogError, match="no usable lines"):
        read_log(write_log(tmp_path, ["junk", {"x": 1}]))
    with pytest.raises(LogError, match="larger than"):
        read_log(write_log(tmp_path, [{"input": "hello"}]), max_bytes=3)


# --- drafts: nothing sensitive is ever written -------------------------------------------------------

SECRETS = ["jane.doe@example.org", "4111 1111 1111 1111", "sk-abcdefghijklmnop1234", "Maria Gonzalez", "415-555-0132"]


def secret_log(tmp_path):
    rows = [{"input": f"Please refund order {i}, contact {SECRETS[0]}, card {SECRETS[1]}, key {SECRETS[2]}, my name is {SECRETS[3]}, phone {SECRETS[4]}",
             "output": f"Sure {SECRETS[0]}, done"} for i in range(5)]
    rows += [{"input": "What are your opening hours on weekends?"}, {"input": "Translate good morning into French"}]
    return write_log(tmp_path, rows)


def test_no_secret_reaches_the_case_file_and_it_validates(tmp_path):
    out = tmp_path / "cases.yaml"
    assert main(["draft-cases", str(secret_log(tmp_path)), "--out", str(out), "--output-field", "output"]) == 0
    text = out.read_text(encoding="utf-8")
    for s in SECRETS:
        assert s not in text
    assert "[EMAIL]" in text and "[CARD]" in text and "seen 5 times" in text
    suite = load(out)
    assert len(suite.cases) == 3 and suite.cases[0].id == "log-0001"


def test_build_drafts_counts_redactions_and_clusters(tmp_path):
    items, rep = read_log(secret_log(tmp_path))
    build_drafts(items, rep, count=10)
    assert rep.clusters == 3 and len(rep.drafts) == 3
    assert rep.redactions["email"] == 5 and rep.redactions["card"] == 5 and rep.redactions["name"] == 5
    assert sorted(d.seen for d in rep.drafts) == [1, 1, 5]


def test_count_caps_the_sample_and_seed_makes_it_repeatable(tmp_path):
    rows = [{"input": f"topic{i} {' '.join(random.Random(i).choices(['red', 'blue', 'green', 'cat', 'dog', 'sun', 'moon', 'star'], k=8))}"} for i in range(40)]
    f = write_log(tmp_path, rows)
    outs = []
    for seed in (0, 0, 1):
        o = tmp_path / f"c{seed}{len(outs)}.yaml"
        assert main(["draft-cases", str(f), "--out", str(o), "--count", "6", "--seed", str(seed)]) == 0
        outs.append(o.read_text())
        assert len(load(o).cases) == 6
    assert outs[0] == outs[1] and outs[0] != outs[2]


def test_awkward_text_survives_the_round_trip(tmp_path):
    nasty = ["line one\nline two: with colon # not a comment", "{{input}} and {{ other }} braces", "- dash: start\t\"quotes\" 'single'",
             "emoji 🚀 and ünïcode"]
    f = write_log(tmp_path, [{"input": t, "output": "multi\nline\n# reply"} for t in nasty])
    out = tmp_path / "c.yaml"
    assert main(["draft-cases", str(f), "--out", str(out), "--output-field", "output", "--threshold", "1"]) == 0
    got = {c.vars["input"] for c in load(out).cases}
    assert got == set(nasty)


def test_cli_refuses_to_overwrite_and_validates_the_prompt(tmp_path, capsys):
    log = secret_log(tmp_path)
    out = tmp_path / "c.yaml"
    out.write_text("keep me")
    assert main(["draft-cases", str(log), "--out", str(out)]) == 2
    assert out.read_text() == "keep me" and "exists" in capsys.readouterr().err
    assert main(["draft-cases", str(log), "--out", str(out), "--force", "--prompt", "no placeholder"]) == 2
    assert not out.exists()                                  # an invalid file is not left behind
    assert "do not validate" in capsys.readouterr().err
    assert main(["draft-cases", str(log), "--out", str(out), "--force", "--prompt", "Answer: {{input}}"]) == 0
    assert load(out).prompt == "Answer: {{input}}"


@pytest.mark.parametrize("extra", [["--count", "0"], ["--threshold", "0"], ["--threshold", "2"]])
def test_cli_rejects_bad_numbers(tmp_path, extra, capsys):
    assert main(["draft-cases", str(secret_log(tmp_path)), "--out", str(tmp_path / "c.yaml"), *extra]) == 2


def test_cli_reports_unreadable_logs(tmp_path, capsys):
    assert main(["draft-cases", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "c.yaml")]) == 2
    assert main(["draft-cases", str(write_log(tmp_path, ["junk"])), "--out", str(tmp_path / "c.yaml")]) == 2
    assert main(["draft-cases", str(secret_log(tmp_path)), "--out", str(tmp_path / "no" / "dir" / "c.yaml")]) == 2


def test_summary_output_does_not_echo_log_text(tmp_path, capsys):
    assert main(["draft-cases", str(secret_log(tmp_path)), "--out", str(tmp_path / "c.yaml")]) == 0
    out = capsys.readouterr().out
    assert not any(s in out for s in SECRETS) and "redacted:" in out and "review every draft" in out


def test_shipped_sample_log_numbers_match_the_readme():
    from pathlib import Path
    items, rep = read_log(Path(__file__).parent.parent / "examples" / "logs" / "sample.jsonl")
    build_drafts(items, rep, count=8)
    assert (rep.lines, rep.clusters, len(rep.drafts)) == (120, 13, 8)
    assert rep.redactions == {"email": 21, "name": 8, "phone": 13}


# --- review follow-ups ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,secret", [
    ("josé@example.com", "josé"), ("用户@example.com", "用户"), ("jane@münchen.de", "jane"),
    ("card 4111.1111.1111.1111 ok", "4111"), ("card 4111 1111 1111 1111 123 cvv", "4111"),
    ("ref 20240115 555-123-4567 end", "555-123"), ("call 555-123-4567 x89", "x89"),
    ("my name is Élodie Martin", "Martin"), ("my name is Jane Smith Jones Brown", "Brown"),
    ("go to www.example.com/reset?t=1", "reset"),
])
def test_redaction_gaps_found_in_review_are_closed(text, secret):
    assert secret not in redact(text)[0]


def test_control_characters_in_a_logged_output_do_not_break_the_file(tmp_path):
    f = write_log(tmp_path, [{"input": "hello there", "output": "x\x00y \x1b[31mred\x7f \uffff done"}])
    out = tmp_path / "c.yaml"
    assert main(["draft-cases", str(f), "--out", str(out), "--output-field", "output"]) == 0
    assert len(load(out).cases) == 1


def test_a_request_cannot_pose_as_a_note_or_a_case(tmp_path):
    evil = "first line\n- id: log-0001\nsecond"
    f = write_log(tmp_path, [{"input": evil, "output": "OUT"}])
    out = tmp_path / "c.yaml"
    assert main(["draft-cases", str(f), "--out", str(out), "--output-field", "output"]) == 0
    case = load(out).cases[0]
    assert case.vars["input"] == evil and "OUT" not in case.vars["input"]


def test_dedupe_of_many_identical_requests_is_fast():
    import time
    sig = MinHasher(128, 0).signature(shingles("the same request again and again"))
    start = time.perf_counter()
    cl = dedupe([sig] * 5000, 0.8)
    assert [len(c.members) for c in cl] == [5000]
    assert time.perf_counter() - start < 5          # was quadratic: 3000 copies took 42 s


def test_long_logged_outputs_are_cut_to_the_cap(tmp_path):
    f = write_log(tmp_path, [{"input": "hi", "output": "a-" * 5000}])
    items, _ = read_log(f, output_field="output", max_chars=100)
    assert len(items[0][1]) == 100


def test_out_may_not_be_the_log_itself(tmp_path, capsys):
    f = write_log(tmp_path, [{"input": "hi"}])
    before = f.read_text()
    assert main(["draft-cases", str(f), "--out", str(f), "--force"]) == 2
    assert f.read_text() == before
