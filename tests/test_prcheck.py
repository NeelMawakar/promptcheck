import subprocess
from pathlib import Path

import pytest

from promptcheck import prcheck
from promptcheck.cli import main

GOOD = """name: s
model: fake
prompt: "Summarize: {{text}}"
cases:
%s
"""


def case(i, pattern):
    return (f"  - id: c{i}\n    vars: {{text: t{i}}}\n    expect: [{{type: regex, pattern: \"{pattern}\"}}]\n")


def git(root, *a):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "cases.yaml").write_text(GOOD % "".join(case(i, "Summarize") for i in range(6)))
    git(root, "add", "."); git(root, "commit", "-qm", "base")
    git(root, "checkout", "-qb", "feature")
    return root


def run_check(root, tmp_path, *extra):
    return main(["pr-check", str(root / "cases.yaml"), "--base", "main", "--db", str(tmp_path / "t.db"), *extra])


def test_unchanged_change_passes(repo, tmp_path, capsys):
    assert run_check(repo, tmp_path, "--markdown", str(tmp_path / "s.md")) == 0
    out = capsys.readouterr().out
    assert "0 improved, 0 regressed, 6 unchanged" in out
    assert "No regression" in (tmp_path / "s.md").read_text()


def test_regression_beyond_threshold_fails_and_is_reported(repo, tmp_path, capsys):
    (repo / "cases.yaml").write_text(GOOD % "".join(case(i, "NEVERMATCHES") for i in range(6)))
    html = tmp_path / "r.html"
    assert run_check(repo, tmp_path, "--html", str(html), "--markdown", str(tmp_path / "s.md")) == 1
    assert "6 regressed" in capsys.readouterr().out
    assert "Regressed (6)" in html.read_text()
    assert "**Regression**" in (tmp_path / "s.md").read_text()


def test_small_regression_inside_noise_does_not_fail(repo, tmp_path, capsys):
    # one of six cases regresses: mean -0.167, but the interval reaches zero, and the
    # default threshold needs the whole interval below -0.05
    (repo / "cases.yaml").write_text(GOOD % (case(0, "NEVERMATCHES") + "".join(case(i, "Summarize") for i in range(1, 6))))
    assert run_check(repo, tmp_path) == 0
    assert "1 regressed" in capsys.readouterr().out


def test_improvement_passes(repo, tmp_path):
    git(repo, "checkout", "-q", "main")
    (repo / "cases.yaml").write_text(GOOD % "".join(case(i, "NEVERMATCHES") for i in range(6)))
    git(repo, "commit", "-qam", "bad base")
    git(repo, "checkout", "-qb", "fix")
    (repo / "cases.yaml").write_text(GOOD % "".join(case(i, "Summarize") for i in range(6)))
    assert run_check(repo, tmp_path) == 0


def test_baseline_comes_from_merge_base_not_branch_tip(repo, tmp_path, capsys):
    git(repo, "checkout", "-q", "main")  # main moves on after the branch was cut
    (repo / "cases.yaml").write_text(GOOD % "".join(case(i, "NEVERMATCHES") for i in range(6)))
    git(repo, "commit", "-qam", "main gets worse")
    git(repo, "checkout", "-q", "feature")
    assert run_check(repo, tmp_path) == 0  # feature equals the merge base
    assert "0 improved, 0 regressed, 6 unchanged" in capsys.readouterr().out


def test_new_case_file_has_nothing_to_compare(repo, tmp_path, capsys):
    (repo / "new.yaml").write_text(GOOD % case(0, "Summarize"))
    assert main(["pr-check", str(repo / "new.yaml"), "--base", "main", "--db", str(tmp_path / "t.db")]) == 0
    assert "nothing to compare" in capsys.readouterr().out


def test_broken_head_case_file_fails_closed(repo, tmp_path, capsys):
    (repo / "cases.yaml").write_text("name: x\n")
    assert run_check(repo, tmp_path) == 2


def test_unknown_ref_and_non_repo_are_errors(repo, tmp_path, capsys):
    assert main(["pr-check", str(repo / "cases.yaml"), "--base", "nope", "--db", str(tmp_path / "t.db")]) == 2
    loose = tmp_path / "loose"; loose.mkdir(); (loose / "c.yaml").write_text(GOOD % case(0, "x"))
    assert main(["pr-check", str(loose / "c.yaml"), "--base", "main", "--db", str(tmp_path / "t.db")]) == 2
    assert "error:" in capsys.readouterr().err


def test_extract_skips_escaping_and_link_entries(tmp_path):
    import io, tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name in ("ok.txt", "../evil.txt"):
            info = tarfile.TarInfo(name); info.size = 1; t.addfile(info, io.BytesIO(b"x"))
        link = tarfile.TarInfo("ln"); link.type = tarfile.SYMTYPE; link.linkname = "/etc/passwd"; t.addfile(link)
    buf.seek(0)
    dest = tmp_path / "d"; dest.mkdir()
    orig = prcheck._git
    prcheck._git = lambda *a, **k: buf.getvalue()
    try:
        prcheck.extract(tmp_path, "x", dest)
    finally:
        prcheck._git = orig
    assert (dest / "ok.txt").exists() and not (tmp_path / "evil.txt").exists() and not (dest / "ln").exists()


def test_python_grader_edited_in_the_change_is_seen(repo, tmp_path, capsys):
    # the base and head copies of one module have the same name: the head run must not reuse the base's
    git(repo, "checkout", "-q", "main")
    (repo / "g.py").write_text("def ok(output):\n    return True\n")
    text = GOOD % "".join(f"  - id: c{i}\n    vars: {{text: t}}\n    expect: [{{type: python, function: 'g:ok'}}]\n" for i in range(6))
    (repo / "cases.yaml").write_text(text)
    git(repo, "add", "."); git(repo, "commit", "-qm", "grader")
    git(repo, "checkout", "-qb", "break-grader")
    (repo / "g.py").write_text("def ok(output):\n    return False\n")
    assert run_check(repo, tmp_path) == 1
    assert "6 regressed" in capsys.readouterr().out
