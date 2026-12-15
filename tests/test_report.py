import re
from pathlib import Path

from promptcheck.cli import main
from promptcheck.report import MAX_DIFF_TOKENS, diff_html

CASES = """name: s
model: fake
prompt: "{prompt} {{text}}"
cases:
  - id: one
    vars: {text: "<i>alpha</i>"}
    expect: [{type: regex, pattern: "ZZZ"}]
  - id: two
    vars: {text: beta}
    repeat: 2
    expect: [{type: regex, pattern: "echo"}]
  - id: only_a
    vars: {text: x}
    expect: [{type: regex, pattern: "echo"}]
"""


def make_runs(tmp_path, a_pat="ZZZ", b_pat="Shout", a_prompt="Say", b_prompt="Shout"):
    db = str(tmp_path / "t.db")
    for name, prompt, pat in (("a", a_prompt, a_pat), ("b", b_prompt, b_pat)):
        f = tmp_path / f"{name}.yaml"
        text = CASES.replace("{prompt}", prompt).replace("ZZZ", pat)
        if name == "b":
            text = text.replace("  - id: only_a\n    vars: {text: x}\n    expect: [{type: regex, pattern: \"echo\"}]\n", "")
        f.write_text(text)
        main(["run", str(f), "--db", db])
    return db


def test_diff_marks_changed_words_and_escapes():
    d = diff_html("keep <script>alert(1)</script> old", "keep <script>alert(1)</script> new")
    assert "<del>old</del>" in d and "<ins>new</ins>" in d
    assert "<script>" not in d and "&lt;script&gt;" in d


def test_diff_identical_and_empty():
    assert diff_html("a b", "a b") == "a b"
    assert diff_html("", "x") == "<ins>x</ins>"
    assert diff_html("x", "") == "<del>x</del>"


def test_diff_long_output_is_cut_and_says_so():
    d = diff_html("a " * 50_000, "b " * 50_000)  # repetitive input must stay fast
    assert "only its start is compared" in d


def test_diff_shared_head_and_tail_are_kept_outside_the_markup():
    assert diff_html("one two three", "one 2 three") == "one <del>two</del><ins>2</ins> three"


def test_report_sections_escaping_and_self_containment(tmp_path, capsys):
    db = make_runs(tmp_path)
    out = tmp_path / "r.html"
    capsys.readouterr()
    assert main(["compare", "1", "2", "--db", db, "--html", str(out)]) == 0
    html = out.read_text()
    assert "wrote" in capsys.readouterr().out
    assert "<h2>Improved (1)</h2>" in html and "<h2>Unchanged (1)</h2>" in html
    assert "<h2>Regressed" not in html  # empty sections are omitted
    assert "&lt;i&gt;alpha&lt;/i&gt;" in html and "<i>alpha</i>" not in html  # model output escaped
    assert "<del>Say</del>" in html and "<ins>Shout</ins>" in html
    assert "Only in run A" in html and "only_a" in html
    assert "repeat 1" in html  # both repeats of case two are shown
    assert "<script" not in html and not re.search(r"(src|href)=", html)
    assert "default-src 'none'" in html


def test_regression_section_and_failed_check_detail(tmp_path, capsys):
    db = make_runs(tmp_path, a_pat="Say", b_pat="ZZZ")  # B fails case one
    out = tmp_path / "r.html"
    main(["compare", "1", "2", "--db", db, "--html", str(out)])
    html = out.read_text()
    assert "<h2>Regressed (1)</h2>" in html and "FAIL" in html


def test_unwritable_report_path_is_an_error(tmp_path, capsys):
    db = make_runs(tmp_path)
    capsys.readouterr()
    assert main(["compare", "1", "2", "--db", db, "--html", str(tmp_path / "no" / "r.html")]) == 2
    assert "cannot write" in capsys.readouterr().err


def test_diff_keeps_unchanged_tail_after_a_truncated_middle():
    d = diff_html("x " * 5000 + "END", "y " * 5000 + "END")
    assert d.endswith("END</span>") is False and "END" in d and "only its start is compared" in d


def test_markdown_escapes_suite_name():
    from promptcheck.compare import compare
    from promptcheck.report import render_markdown
    from promptcheck.store import RunSummary
    s = RunSummary(1, "x <img src=x> **b**", "fake", 0.0, 0.0, 1, 0, 0, 0, 0, 0.0)
    md = render_markdown(s, s, compare({"a": 1.0}, {"a": 0.0}))
    assert "<img" not in md and "\\*\\*b" in md
