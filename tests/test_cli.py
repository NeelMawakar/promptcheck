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
