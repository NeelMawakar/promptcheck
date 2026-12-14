import subprocess
import sys
from pathlib import Path

from promptcheck.cli import main

EX = Path(__file__).parent.parent / "examples" / "summarizer.yaml"


def test_validate_ok(capsys):
    assert main(["validate", str(EX)]) == 0
    assert "ok (2 cases, 4 runs)" in capsys.readouterr().out


def test_validate_reports_errors_and_nonzero(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\n")
    assert main(["validate", str(EX), str(bad)]) == 1
    cap = capsys.readouterr()
    assert "ok" in cap.out and f"{bad}:1: missing required key 'prompt'" in cap.err


def test_missing_file(tmp_path, capsys):
    assert main(["validate", str(tmp_path / "nope.yaml")]) == 1
    assert "cannot read file" in capsys.readouterr().err


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "promptcheck", "--version"], capture_output=True, text=True)
    assert r.returncode == 0 and "promptcheck 0.1.0" in r.stdout


def test_run_prints_one_line_per_attempt_group(tmp_path, capsys):
    assert main(["run", str(EX), "--db", str(tmp_path / "t.db")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6 and lines[-2] == 'graded: 4/4 jobs passed' and lines[-1].startswith('run 1: 4 jobs') and lines[0].startswith('cat#0\tok\t1 attempt(s)\t"echo: Summarize')


def test_run_rejects_unknown_model_and_bad_config(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text(EX.read_text().replace("model: fake", "model: gpt-x"))
    assert main(["run", str(f), "--db", str(tmp_path / "t.db")]) == 2 and "no provider yet" in capsys.readouterr().err
    assert main(["run", str(EX), "--db", str(tmp_path / "t.db"), "--concurrency", "0"]) == 2


def test_run_exit_codes_and_escaped_output(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text(EX.read_text().replace("model: fake", 'model: fake\nparams: {fake_response: "a\\nb"}'))
    assert main(["run", str(f), "--db", str(tmp_path / "t.db")]) == 1  # graders fail on "a\nb", so the exit code is 1
    out = capsys.readouterr().out
    assert '"a\\nb"' in out and len(out.splitlines()) == 6
    f.write_text("name: x\n")
    assert main(["run", str(f), "--db", str(tmp_path / "t.db")]) == 2  # broken setup is not a prompt failure
    f.write_text(EX.read_text().replace("model: fake", "model: fake\nparams: {fake_latency: 1}"))
    assert main(["run", str(f), "--db", str(tmp_path / "t.db"), "--timeout", "0.01", "--retries", "0"]) == 1  # a job failed
