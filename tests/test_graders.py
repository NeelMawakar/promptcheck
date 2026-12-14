import json
from pathlib import Path

import pytest

from promptcheck.cases import CaseFileError, parse
from promptcheck.cli import main
from promptcheck.graders import (
    GraderSetupError, grade_exact, grade_json_schema, grade_regex, grade_results, load_functions,
    parse_json_output, schema_errors, schema_problems,
)
from promptcheck.runner import RunResult
from promptcheck.store import Store

FIX = Path(__file__).parent / "graders_fixture"


def ok(schema, value):
    return schema_errors(value, schema) == []


def test_exact_options():
    assert grade_exact("Hi", {"value": "Hi"}).passed
    assert not grade_exact("hi", {"value": "Hi"}).passed
    assert grade_exact("hi", {"value": "Hi", "ignore_case": True}).passed
    assert not grade_exact(" Hi\n", {"value": "Hi"}).passed
    assert grade_exact(" Hi\n", {"value": "Hi", "strip": True}).passed
    assert grade_exact("STRASSE", {"value": "straße", "ignore_case": True}).passed  # casefold, not lower
    g = grade_exact("x" * 200, {"value": "y"})
    assert not g.passed and len(g.detail) < 200  # long outputs are clipped in the reason


def test_regex_flags_search_semantics():
    assert grade_regex("say CAT now", {"pattern": "cat", "flags": "i"}).passed
    assert not grade_regex("say CAT now", {"pattern": "cat"}).passed
    assert grade_regex("a\nb", {"pattern": "^b$", "flags": "m"}).passed
    assert not grade_regex("a\nb", {"pattern": "^b$"}).passed
    assert grade_regex("a\nb", {"pattern": "a.b", "flags": "s"}).passed
    assert grade_regex("anything", {"pattern": "thing"}).passed  # search, not full match


def test_json_types():
    assert ok({"type": "integer"}, 3) and ok({"type": "integer"}, 3.0)
    assert not ok({"type": "integer"}, 3.5)
    assert not ok({"type": "integer"}, True) and not ok({"type": "number"}, True)  # bool is not a number
    assert ok({"type": ["string", "null"]}, None) and not ok({"type": ["string", "null"]}, 1)
    assert not ok({"type": "integer"}, float("inf"))


def test_json_enum_const_do_not_confuse_bool_and_int():
    assert not ok({"enum": [1]}, True) and ok({"enum": [1, True]}, True)
    assert not ok({"const": 0}, False)
    assert ok({"const": {"a": [1, 2]}}, {"a": [1, 2]}) and not ok({"const": {"a": [1, 2]}}, {"a": [1, True]})


def test_json_object_rules():
    s = {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}, "additionalProperties": False}
    assert ok(s, {"a": "x"})
    assert "missing required property 'a'" in schema_errors({}, s)[0]
    assert "unexpected property 'b'" in schema_errors({"a": "x", "b": 1}, s)[0]
    assert "$.a: expected string, got integer" in schema_errors({"a": 1}, s)
    s2 = {"additionalProperties": {"type": "integer"}}
    assert ok(s2, {"x": 1}) and not ok(s2, {"x": "no"})


def test_json_array_string_number_bounds():
    assert ok({"minItems": 1, "maxItems": 2}, [1]) and not ok({"minItems": 1}, []) and not ok({"maxItems": 1}, [1, 2])
    assert "$[1]" in schema_errors([1, "x"], {"items": {"type": "integer"}})[0]
    assert ok({"minLength": 2, "maxLength": 3}, "ab") and not ok({"maxLength": 1}, "ab")
    assert ok({"maxLength": 1}, "😀")  # one code point
    assert ok({"pattern": "^a"}, "abc") and not ok({"pattern": "^a"}, "bc")
    assert ok({"minimum": 1, "maximum": 3}, 3) and not ok({"minimum": 1}, 0.5) and not ok({"maximum": 3}, 4)
    assert not ok({"exclusiveMinimum": 1}, 1) and not ok({"exclusiveMaximum": 1}, 1)
    assert ok({"minLength": 5}, 3)  # string keywords ignore non-strings, as in the specification


def test_json_combinators_and_booleans():
    assert ok({"anyOf": [{"type": "string"}, {"type": "integer"}]}, 1)
    assert not ok({"anyOf": [{"type": "string"}]}, 1)
    assert ok({"allOf": [{"minimum": 1}, {"maximum": 3}]}, 2) and not ok({"allOf": [{"minimum": 1}, {"maximum": 3}]}, 5)
    assert ok({"oneOf": [{"type": "integer"}, {"type": "string"}]}, 1)
    assert not ok({"oneOf": [{"type": "integer"}, {"minimum": 0}]}, 1)  # matches both
    assert ok({"not": {"type": "string"}}, 1) and not ok({"not": {"type": "string"}}, "x")
    assert ok(True, 1) and not ok(False, 1)
    assert not ok({"properties": {"a": False}}, {"a": 1}) and ok({"properties": {"a": False}}, {})


def test_unsupported_and_malformed_schemas_are_rejected():
    assert any("unsupported keyword '$ref'" in p for p in schema_problems({"$ref": "#/x"}))
    assert any("unsupported keyword 'if'" in p for p in schema_problems({"properties": {"a": {"if": {}}}}))
    assert schema_problems({"title": "t", "description": "d", "type": "string"}) == []
    assert schema_problems({"type": "strng"}) and schema_problems({"required": "a"}) and schema_problems({"minItems": -1})
    assert schema_problems({"pattern": "("}) and schema_problems({"anyOf": []}) and schema_problems(3)


def test_case_file_rejects_unsupported_schema_with_line():
    with pytest.raises(CaseFileError) as e:
        parse("""name: x
model: fake
prompt: p
cases:
  - id: a
    vars: {}
    expect:
      - type: json_schema
        schema: {"$ref": "#/defs"}
      - {type: exact, value: v, ignore_case: "yes"}
""")
    msgs = [p.format("f") for p in e.value.problems]
    assert any("f:9" in m and "unsupported keyword" in m for m in msgs)
    assert any("ignore_case" in m and "true or false" in m for m in msgs)


def test_json_output_parsing():
    assert parse_json_output(' {"a": 1}\n') == {"a": 1}
    assert parse_json_output('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_output('```\n[1]\n```') == [1]
    for bad in ['Sure! {"a": 1}', '{"a": 1} trailing', "", "{'a': 1}"]:
        with pytest.raises(ValueError):
            parse_json_output(bad)
    assert not grade_json_schema("not json", {"schema": {}}).passed
    g = grade_json_schema(json.dumps({"a": 1, "b": 2, "c": 3, "d": 4}), {"schema": {"additionalProperties": False}})
    assert not g.passed and "+1 more" in g.detail


def suite(expect, extra_vars="q: x"):
    return parse(f"name: s\nmodel: fake\nprompt: 'p {{{{q}}}}'\ncases:\n  - {{id: a, vars: {{{extra_vars}}}, expect: {expect}}}\n")


def result(output, error=None):
    return RunResult("a", 0, output, error, 1, 0.0)


def test_python_graders():
    s = suite("[{type: python, function: 'mygraders:long_enough'}, {type: python, function: 'mygraders:with_reason'}]")
    fns = load_functions(s, FIX)
    g = grade_results(s, [result("an x answer")], fns)
    assert [x.passed for x in g] == [True, True]
    g = grade_results(s, [result("abc")], fns)
    assert [x.passed for x in g] == [False, False] and g[1].detail == "missing x"


def test_python_grader_crash_and_bad_return_are_failures_not_errors():
    s = suite("[{type: python, function: 'mygraders:explodes'}, {type: python, function: 'mygraders:wrong_return'}]")
    g = grade_results(s, [result("out")], load_functions(s, FIX))
    assert not g[0].passed and "RuntimeError: bad grader" in g[0].detail
    assert not g[1].passed and "must return a bool" in g[1].detail


@pytest.mark.parametrize("ref", ["nomodule:f", "mygraders:missing"])
def test_python_grader_setup_errors(ref):
    with pytest.raises(GraderSetupError, match="cannot load grader"):
        load_functions(suite(f"[{{type: python, function: '{ref}'}}]"), FIX)


def test_errored_job_fails_without_grading():
    s = suite("[{type: exact, value: x}]")
    g = grade_results(s, [result(None, "timed out")])
    assert len(g) == 1 and not g[0].passed and g[0].index == -1 and "timed out" in g[0].detail


def test_all_graders_in_a_case_must_pass_and_judge_is_skipped():
    s = suite("[{type: exact, value: x}, {type: regex, pattern: y}, {type: llm_judge, rubric: r}]")
    g = grade_results(s, [result("x")])
    assert [(x.index, x.passed) for x in g] == [(0, True), (1, False)]


def write_case(tmp_path, expect):
    f = tmp_path / "c.yaml"
    f.write_text(f"name: t\nmodel: fake\nprompt: 'hello {{{{x}}}}'\ncases:\n  - {{id: a, vars: {{x: w}}, expect: {expect}}}\n")
    return str(f)


def test_cli_grades_stores_and_sets_exit_code(tmp_path, capsys):
    db = str(tmp_path / "d.db")
    assert main(["run", write_case(tmp_path, "[{type: regex, pattern: 'echo: hello w'}]"), "--db", db]) == 0
    assert "graded: 1/1 jobs passed" in capsys.readouterr().out
    assert main(["run", write_case(tmp_path, "[{type: exact, value: nope}]"), "--db", db]) == 1
    out = capsys.readouterr().out
    assert "FAIL: [exact] expected 'nope'" in out and "graded: 0/1 jobs passed" in out
    with Store(db) as s:
        assert [g.passed for g in s.grades(2)] == [False] and s.grades(1)[0].type == "regex"


def test_cli_python_grader_loaded_from_case_file_folder(tmp_path, capsys):
    (tmp_path / "mine.py").write_text("def check(output):\n    return output.startswith('echo')\n")
    assert main(["run", write_case(tmp_path, "[{type: python, function: 'mine:check'}]"), "--db", str(tmp_path / "d.db")]) == 0


def test_cli_bad_python_grader_fails_before_any_run(tmp_path, capsys):
    db = tmp_path / "d.db"
    assert main(["run", write_case(tmp_path, "[{type: python, function: 'ghost:f'}]"), "--db", str(db)]) == 2
    assert "cannot load grader" in capsys.readouterr().err
    assert not db.exists()  # nothing was run or stored


def test_grader_calling_sys_exit_is_a_failed_check():
    s = suite("[{type: python, function: 'mygraders:exits'}]")
    g = grade_results(s, [result("o")], load_functions(s, FIX))
    assert not g[0].passed and "SystemExit" in g[0].detail


def test_default_parameter_is_not_given_vars():
    s = suite("[{type: python, function: 'mygraders:with_default'}]")
    assert grade_results(s, [result("o")], load_functions(s, FIX))[0].passed


@pytest.mark.parametrize("text", ["NaN", "Infinity", "-Infinity"])
def test_non_standard_json_constants_are_rejected(text):
    assert not grade_json_schema(text, {"schema": {"type": "number"}}).passed


def test_deeply_nested_output_fails_instead_of_crashing():
    g = grade_json_schema("[" * 100000, {"schema": {}})
    assert not g.passed and "nested too deeply" in g.detail


def test_deeply_nested_schema_is_a_validation_problem():
    from promptcheck.cases import _Collector, _validate_grader

    deep: dict = {}
    for _ in range(3000):
        deep = {"items": deep}
    c = _Collector(None)
    _validate_grader(c, ("g",), {"type": "json_schema", "schema": deep})
    assert [p.message for p in c.problems] == ["schema is nested too deeply"]
