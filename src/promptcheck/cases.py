"""Case file format: loading and validation.

A case file is YAML. Validation never stops at the first problem: it collects
every error with the line it points at, so one run shows everything to fix.

    name: summarizer
    prompt: "Summarize in one line: {{text}}"
    model: fake
    cases:
      - id: short
        vars: {text: "The cat sat."}
        repeat: 3
        expect:
          - {type: regex, pattern: "cat"}
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import SafeConstructor

GRADER_TYPES = {
    # type -> (required keys, optional keys)
    "exact": ({"value"}, {"ignore_case", "strip"}),
    "regex": ({"pattern"}, {"flags"}),
    "json_schema": ({"schema"}, set()),
    "python": ({"function"}, set()),
    "llm_judge": ({"rubric"}, {"model", "pass_score"}),
}
REGEX_FLAGS = {"i", "m", "s"}
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
TOP_KEYS = {"name", "prompt", "model", "system", "params", "cases"}
CASE_KEYS = {"id", "vars", "expect", "repeat"}


@dataclass(frozen=True)
class Problem:
    path: str
    line: int | None
    message: str

    def format(self, filename: str) -> str:
        where = f"{filename}:{self.line}" if self.line else filename
        return f"{where}: {self.path}: {self.message}" if self.path else f"{where}: {self.message}"


class CaseFileError(Exception):
    def __init__(self, filename: str, problems: list[Problem]):
        self.filename = filename
        self.problems = problems
        super().__init__("\n".join(p.format(filename) for p in problems))


@dataclass(frozen=True)
class Case:
    id: str
    vars: dict[str, Any]
    expect: list[dict[str, Any]]
    repeat: int = 1

    def render(self, template: str) -> str:
        return PLACEHOLDER.sub(lambda m: str(self.vars[m.group(1)]), template)


@dataclass(frozen=True)
class Suite:
    name: str
    prompt: str
    model: str
    cases: list[Case]
    system: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


def placeholders(template: str) -> set[str]:
    return set(PLACEHOLDER.findall(template))


def _node_at(root: yaml.Node | None, path: tuple) -> yaml.Node | None:
    """Follow a path of keys/indexes down the YAML node tree (for line numbers)."""
    node = root
    for step in path:
        if isinstance(node, yaml.MappingNode):
            for k, v in node.value:
                if k.value == step:
                    node = v
                    break
            else:
                return node
        elif isinstance(node, yaml.SequenceNode) and isinstance(step, int):
            node = node.value[step]
        else:
            return node
    return node


def _fmt_path(path: tuple) -> str:
    out = ""
    for step in path:
        out += f"[{step}]" if isinstance(step, int) else (f".{step}" if out else str(step))
    return out


class _Collector:
    def __init__(self, root: yaml.Node | None):
        self.root = root
        self.problems: list[Problem] = []

    def add(self, path: tuple, message: str) -> None:
        node = _node_at(self.root, path)
        line = node.start_mark.line + 1 if node is not None else None
        self.problems.append(Problem(_fmt_path(path), line, message))


def _validate_grader(c: _Collector, path: tuple, g: Any) -> None:
    if not isinstance(g, dict):
        c.add(path, "must be a mapping with a 'type'")
        return
    t = g.get("type")
    if not isinstance(t, str) or t not in GRADER_TYPES:
        c.add(path + ("type",), f"unknown grader type {t!r}; expected one of {sorted(GRADER_TYPES)}")
        return
    required, optional = GRADER_TYPES[t]
    for key in sorted(required - g.keys()):
        c.add(path, f"grader '{t}' needs '{key}'")
    for key in sorted(g.keys() - required - optional - {"type"}, key=str):
        c.add(path + (key,), f"unknown key for grader '{t}'")
    if t == "regex" and isinstance(g.get("pattern"), str):
        flags = g.get("flags", "")
        bad = set(flags) - REGEX_FLAGS if isinstance(flags, str) else None
        if bad is None or bad:
            c.add(path + ("flags",), f"flags must be a string of {sorted(REGEX_FLAGS)}")
        try:
            re.compile(g["pattern"])
        except re.error as e:
            c.add(path + ("pattern",), f"invalid regular expression: {e}")
    elif t == "regex" and "pattern" in g:
        c.add(path + ("pattern",), "must be a string")
    if t == "exact" and "value" in g and not isinstance(g["value"], str):
        c.add(path + ("value",), "must be a string")
    if t == "exact":
        for opt in ("ignore_case", "strip"):
            if opt in g and not isinstance(g[opt], bool):
                c.add(path + (opt,), "must be true or false")
    if t == "json_schema" and "schema" in g:
        from .graders import schema_problems  # local import: graders imports this module
        try:
            problems = schema_problems(g["schema"])
        except RecursionError:
            problems = ["schema is nested too deeply"]
        for msg in problems:
            c.add(path + ("schema",), msg)
    if t == "python" and "function" in g:
        f = g["function"]
        if not (isinstance(f, str) and re.fullmatch(r"[\w.]+:[A-Za-z_]\w*", f)):
            c.add(path + ("function",), "must look like 'module.path:function_name'")
    if t == "llm_judge":
        if "rubric" in g and not (isinstance(g["rubric"], str) and g["rubric"].strip()):
            c.add(path + ("rubric",), "must be non-empty text")
        if "model" in g and not (isinstance(g["model"], str) and g["model"].strip()):
            c.add(path + ("model",), "must be non-empty text")
        ps = g.get("pass_score")
        if "pass_score" in g and not (isinstance(ps, (int, float)) and not isinstance(ps, bool) and 0 <= ps <= 1):
            c.add(path + ("pass_score",), "must be a number between 0 and 1")


def _validate(c: _Collector, data: Any) -> None:
    if not isinstance(data, dict):
        c.add((), "top level must be a mapping")
        return
    for key in sorted(data.keys() - TOP_KEYS, key=str):
        c.add((key,), f"unknown key (expected one of {sorted(TOP_KEYS)})")
    for key in ("name", "prompt", "model"):
        if key not in data:
            c.add((), f"missing required key '{key}'")
        elif not isinstance(data[key], str) or not data[key].strip():
            c.add((key,), "must be non-empty text")
    if "system" in data and not isinstance(data["system"], str):
        c.add(("system",), "must be text")
    if "params" in data and not isinstance(data["params"], dict):
        c.add(("params",), "must be a mapping")

    cases = data.get("cases")
    if cases is None:
        c.add((), "missing required key 'cases'")
        return
    if not isinstance(cases, list) or not cases:
        c.add(("cases",), "must be a non-empty list")
        return

    prompt = data.get("prompt") if isinstance(data.get("prompt"), str) else ""
    needed = placeholders(prompt) | placeholders(data.get("system") or "" if isinstance(data.get("system"), str) else "")
    seen: dict[str, int] = {}
    for i, case in enumerate(cases):
        p = ("cases", i)
        if not isinstance(case, dict):
            c.add(p, "must be a mapping")
            continue
        for key in sorted(case.keys() - CASE_KEYS, key=str):
            c.add(p + (key,), f"unknown key (expected one of {sorted(CASE_KEYS)})")
        cid = case.get("id")
        if not isinstance(cid, str) or not ID_RE.fullmatch(cid):
            c.add(p + ("id",), "required; letters, digits, '_', '-' and '.' only")
        elif cid in seen:
            c.add(p + ("id",), f"duplicate id {cid!r} (first used by cases[{seen[cid]}])")
        else:
            seen[cid] = i
        v = case.get("vars", {})
        if not isinstance(v, dict):
            c.add(p + ("vars",), "must be a mapping")
        else:
            for name in sorted(needed - v.keys()):
                c.add(p + ("vars",) if "vars" in case else p, f"missing variable '{name}' used by the prompt")
            for name in sorted(v.keys() - needed, key=str):
                c.add(p + ("vars", name), "unused variable (the prompt never mentions it)")
        r = case.get("repeat", 1)
        if isinstance(r, bool) or not isinstance(r, int) or not 1 <= r <= 100:
            c.add(p + ("repeat",), "must be a whole number from 1 to 100")
        expect = case.get("expect")
        if not isinstance(expect, list) or not expect:
            c.add(p + ("expect",) if "expect" in case else p, "needs a non-empty 'expect' list")
        else:
            for j, g in enumerate(expect):
                _validate_grader(c, p + ("expect", j), g)


def parse(text: str) -> Suite:
    """Parse and validate case-file text. Raises CaseFileError listing every problem."""
    return _parse(text, "<string>")


def _find_duplicate_keys(c: "_Collector", node: yaml.Node | None, path: tuple) -> None:
    """PyYAML silently keeps the last of two equal keys, which would drop checks."""
    if isinstance(node, yaml.MappingNode):
        seen: set = set()
        for k, v in node.value:
            key = getattr(k, "value", None)
            if isinstance(key, str) and key in seen:
                c.problems.append(Problem(_fmt_path(path + (key,)), k.start_mark.line + 1, f"duplicate key {key!r}"))
            seen.add(key)
            _find_duplicate_keys(c, v, path + (key,))
    elif isinstance(node, yaml.SequenceNode):
        for i, v in enumerate(node.value):
            _find_duplicate_keys(c, v, path + (i,))


def _parse(text: str, filename: str) -> Suite:
    try:
        root = yaml.compose(text, Loader=yaml.SafeLoader)
        data = SafeConstructor().construct_object(root, deep=True) if root is not None else None
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        line = mark.line + 1 if mark else None
        msg = getattr(e, "problem", None) or "invalid YAML"
        raise CaseFileError(filename, [Problem("", line, f"YAML syntax error: {msg}")]) from None
    c = _Collector(root)
    _find_duplicate_keys(c, root, ())
    _validate(c, data)
    if c.problems:
        raise CaseFileError(filename, c.problems)
    return Suite(
        name=data["name"],
        prompt=data["prompt"],
        model=data["model"],
        system=data.get("system"),
        params=data.get("params", {}),
        cases=[
            Case(id=x["id"], vars=x.get("vars", {}), expect=x["expect"], repeat=x.get("repeat", 1))
            for x in data["cases"]
        ],
    )


def load(path: str | Path) -> Suite:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise CaseFileError(str(p), [Problem("", None, f"cannot read file: {e.__class__.__name__}")]) from None
    return _parse(text, str(p))
