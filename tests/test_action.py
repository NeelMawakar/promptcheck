from pathlib import Path

import yaml

ACTION = Path(__file__).parent.parent / "action.yml"


def load():
    return yaml.safe_load(ACTION.read_text())


def test_action_is_composite_and_declares_inputs():
    a = load()
    assert a["runs"]["using"] == "composite"
    assert a["inputs"]["cases"]["required"] is True
    assert float(a["inputs"]["fail-below"]["default"]) == 0.05


def test_no_input_is_interpolated_into_a_shell_script():
    # `${{ inputs.x }}` inside `run:` would let a pull request's values inject shell commands;
    # they must travel through env: instead.
    for step in load()["runs"]["steps"]:
        if "run" in step:
            assert "${{" not in step["run"], step["name"]
            assert step["shell"] == "bash"


def test_the_action_requests_no_secrets():
    text = ACTION.read_text()
    assert "secrets." not in text and "GITHUB_TOKEN" not in text.replace("GITHUB_STEP_SUMMARY", "")
