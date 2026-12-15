"""The worked example's published numbers are pinned here, so the README cannot drift from the code."""
import asyncio
from pathlib import Path

import yaml

from promptcheck.cli import main
from promptcheck.providers import FakeProvider, Request

EX = Path(__file__).parent.parent / "examples" / "tickets"


def test_fake_rules_first_match_wins_and_default_is_echo():
    rules = [{"when": "alpha", "reply": "A"}, {"when": "al", "reply": "B"}]

    def ask(prompt, **params):
        return asyncio.run(FakeProvider().complete(Request("fake", prompt, params=params))).text
    assert ask("alpha", fake_rules=rules) == "A"
    assert ask("also", fake_rules=rules) == "B"
    assert ask("zzz", fake_rules=rules) == "echo: zzz"
    assert ask("zzz") == "echo: zzz"


def test_both_versions_share_the_same_cases_and_differ_in_prompt_and_rules():
    v1, v2 = (yaml.safe_load((EX / f"v{n}.yaml").read_text()) for n in (1, 2))
    assert v1["cases"] == v2["cases"] and len(v1["cases"]) == 20
    assert v1["prompt"] != v2["prompt"] and v1["params"] != v2["params"]


def test_example_workflow_numbers(tmp_path, capsys):
    db = str(tmp_path / "t.db")
    assert main(["run", str(EX / "v1.yaml"), "--db", db]) == 1
    assert "graded: 12/20 jobs passed" in capsys.readouterr().out
    assert main(["run", str(EX / "v2.yaml"), "--db", db]) == 1
    assert "graded: 18/20 jobs passed" in capsys.readouterr().out
    html = tmp_path / "r.html"
    assert main(["compare", "1", "2", "--db", db, "--html", str(html), "--fail-below", "0.05"]) == 0
    out = capsys.readouterr().out
    assert "7 improved, 1 regressed, 12 unchanged" in out and "excludes zero" in out
    page = html.read_text()
    assert "Regressed (1)" in page and "t15" in page


def test_swapping_the_versions_is_flagged_as_a_regression(tmp_path, capsys):
    db = str(tmp_path / "t.db")
    main(["run", str(EX / "v2.yaml"), "--db", db])
    main(["run", str(EX / "v1.yaml"), "--db", db])
    capsys.readouterr()
    assert main(["compare", "1", "2", "--db", db, "--fail-below", "0.04"]) == 1
    assert "regression:" in capsys.readouterr().out
