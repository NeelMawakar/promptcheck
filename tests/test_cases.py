import pytest

from promptcheck.cases import CaseFileError, parse

GOOD = """
name: s
model: fake
prompt: "Say {{ word }} to {{who}}"
cases:
  - id: a
    vars: {word: hi, who: bob}
    expect: [{type: exact, value: "hi bob"}]
"""


def problems(text):
    with pytest.raises(CaseFileError) as e:
        parse(text)
    return e.value.problems


def test_valid_file_parses_and_renders():
    s = parse(GOOD)
    assert s.name == "s" and s.cases[0].repeat == 1
    assert s.cases[0].render(s.prompt) == "Say hi to bob"


def test_all_errors_are_reported_together_with_lines():
    ps = problems("""name: s
model: fake
prompt: "Hi {{x}}"
cases:
  - id: a
    vars: {x: 1}
    expect: [{type: nope}]
  - id: a
    vars: {}
    repeat: 0
    expect: []
""")
    msgs = [(p.line, p.path, p.message) for p in ps]
    assert any(l == 7 and "unknown grader type" in m for l, _, m in msgs)
    assert any(l == 8 and "duplicate id" in m for l, _, m in msgs)
    assert any("missing variable 'x'" in m for _, _, m in msgs)
    assert any(l == 10 and p == "cases[1].repeat" for l, p, _ in msgs)
    assert any("non-empty 'expect'" in m for _, _, m in msgs)


def test_yaml_syntax_error_has_line():
    ps = problems("name: [unclosed\nmodel: x")
    assert len(ps) == 1 and "YAML syntax error" in ps[0].message and ps[0].line


@pytest.mark.parametrize("text", ["", "- a\n- b", "42"])
def test_wrong_top_level(text):
    assert "top level" in problems(text)[0].message


def test_unknown_and_missing_top_keys():
    ps = problems("name: s\nbogus: 1\ncases: [{id: a, expect: [{type: exact, value: x}]}]")
    text = " ".join(p.message for p in ps)
    assert "unknown key" in text and "missing required key 'prompt'" in text and "'model'" in text


def test_unused_variable_flagged():
    ps = problems(GOOD.replace("{word: hi, who: bob}", "{word: hi, who: bob, extra: 1}"))
    assert ps[0].path == "cases[0].vars.extra"


@pytest.mark.parametrize("grader,fragment", [
    ("{type: regex, pattern: '('}", "invalid regular expression"),
    ("{type: regex, pattern: a, flags: z}", "flags"),
    ("{type: exact}", "needs 'value'"),
    ("{type: exact, value: 3}", "must be a string"),
    ("{type: python, function: notamodule}", "module.path:function_name"),
    ("{type: json_schema, schema: 3}", "JSON Schema"),
    ("{type: llm_judge, rubric: ok, pass_score: 2}", "between 0 and 1"),
    ("{type: exact, value: a, extra: 1}", "unknown key"),
    ("[1]", "mapping"),
])
def test_grader_validation(grader, fragment):
    ps = problems(GOOD.replace('{type: exact, value: "hi bob"}', grader))
    assert any(fragment in p.message for p in ps), ps


def test_valid_graders_accepted():
    for g in ["{type: regex, pattern: '^a', flags: im}", "{type: json_schema, schema: {type: object}}",
              "{type: python, function: 'm.n:f'}", "{type: llm_judge, rubric: be kind, pass_score: 0.5}"]:
        parse(GOOD.replace('{type: exact, value: "hi bob"}', g))


@pytest.mark.parametrize("repeat", ["true", "1.5", "101", "'3'"])
def test_bad_repeat(repeat):
    ps = problems(GOOD.replace("    expect:", f"    repeat: {repeat}\n    expect:"))
    assert ps[0].path == "cases[0].repeat"


def test_bad_id():
    assert problems(GOOD.replace("id: a", "id: 'a b'"))[0].path == "cases[0].id"


def test_unhashable_or_odd_grader_does_not_crash():
    for g in ["{type: [a]}", "{type: {a: b}}", "{type: exact, value: v, 1: a, b: c}"]:
        assert problems(GOOD.replace('{type: exact, value: "hi bob"}', g))


def test_id_with_trailing_newline_rejected():
    assert problems(GOOD.replace("id: a", 'id: "a\\n"'))[0].path == "cases[0].id"


def test_duplicate_yaml_keys_rejected_with_line():
    ps = problems("name: a\nname: b\n" + GOOD.strip().split("\n", 1)[1])
    assert any("duplicate key 'name'" in p.message and p.line == 2 for p in ps)
    ps = problems(GOOD.replace("{word: hi, who: bob}", "{word: hi, word: x, who: bob}"))
    assert any(p.path == "cases[0].vars.word" for p in ps)
