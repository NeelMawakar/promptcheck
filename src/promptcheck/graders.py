"""Deterministic graders: exact, regex, JSON schema and Python function.

A grader looks at one output and says pass or fail with a short reason. A job
passes when every grader in its case's `expect` list passes. A job that errored
has no output and fails without being graded.

The JSON Schema checker is hand-written and supports a documented subset of
the keywords (see SUPPORTED_KEYWORDS). Schemas using anything else are rejected
when the case file is validated, never silently ignored, because a keyword that
is skipped would make a check pass that should fail.
"""
from __future__ import annotations

import importlib
import inspect
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .cases import Suite
from .runner import RunResult

_FLAG_BITS = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}

# Keywords that only describe the schema; they never change what is valid.
ANNOTATIONS = {"title", "description", "default", "examples", "$comment", "$schema"}
SUPPORTED_KEYWORDS = ANNOTATIONS | {
    "type", "enum", "const", "properties", "required", "additionalProperties",
    "items", "minItems", "maxItems", "minimum", "maximum", "exclusiveMinimum",
    "exclusiveMaximum", "minLength", "maxLength", "pattern", "anyOf", "allOf",
    "oneOf", "not",
}
_TYPES = {"null", "boolean", "integer", "number", "string", "array", "object"}


@dataclass(frozen=True)
class Grade:
    passed: bool
    detail: str  # why; empty when it passed without anything to say


@dataclass(frozen=True)
class JobGrade:
    case_id: str
    repeat: int
    index: int  # position in the case's expect list; -1 when the job itself errored
    type: str
    passed: bool
    detail: str


# --- JSON Schema subset -----------------------------------------------------

def schema_problems(schema: Any, path: str = "schema") -> list[str]:
    """Reasons this schema cannot be used (unsupported keyword, malformed value)."""
    if schema is True or schema is False:
        return []
    if not isinstance(schema, dict):
        return [f"{path}: must be a JSON Schema object or boolean"]
    out: list[str] = []
    for k in schema:
        if k not in SUPPORTED_KEYWORDS:
            out.append(f"{path}: unsupported keyword {k!r} (supported: {sorted(SUPPORTED_KEYWORDS - ANNOTATIONS)})")
    t = schema.get("type")
    if t is not None:
        names = t if isinstance(t, list) else [t]
        if not names or not all(isinstance(n, str) and n in _TYPES for n in names):
            out.append(f"{path}.type: must be one of {sorted(_TYPES)} or a list of them")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except (re.error, TypeError) as e:
            out.append(f"{path}.pattern: invalid regular expression ({e})")
    if "required" in schema and not (isinstance(schema["required"], list) and all(isinstance(r, str) for r in schema["required"])):
        out.append(f"{path}.required: must be a list of strings")
    if "enum" in schema and not isinstance(schema["enum"], list):
        out.append(f"{path}.enum: must be a list")
    for k in ("minItems", "maxItems", "minLength", "maxLength"):
        if k in schema and not (isinstance(schema[k], int) and not isinstance(schema[k], bool) and schema[k] >= 0):
            out.append(f"{path}.{k}: must be a non-negative integer")
    for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if k in schema and not _is_number(schema[k]):
            out.append(f"{path}.{k}: must be a number")
    for k in ("anyOf", "allOf", "oneOf"):
        if k in schema:
            if isinstance(schema[k], list) and schema[k]:
                for i, sub in enumerate(schema[k]):
                    out += schema_problems(sub, f"{path}.{k}[{i}]")
            else:
                out.append(f"{path}.{k}: must be a non-empty list of schemas")
    if "not" in schema:
        out += schema_problems(schema["not"], f"{path}.not")
    if "items" in schema:
        out += schema_problems(schema["items"], f"{path}.items")
    if "additionalProperties" in schema:
        out += schema_problems(schema["additionalProperties"], f"{path}.additionalProperties")
    if "properties" in schema:
        if isinstance(schema["properties"], dict):
            for name, sub in schema["properties"].items():
                out += schema_problems(sub, f"{path}.properties.{name}")
        else:
            out.append(f"{path}.properties: must be an object")
    return out


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _type_ok(value: Any, t: str) -> bool:
    if t == "null":
        return value is None
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":  # 1.0 counts, as in the specification
        return _is_number(value) and (isinstance(value, int) or (math.isfinite(value) and value == int(value)))
    if t == "number":
        return _is_number(value)
    if t == "string":
        return isinstance(value, str)
    if t == "array":
        return isinstance(value, list)
    return isinstance(value, dict)


def _json_equal(a: Any, b: Any) -> bool:
    """Equality that does not treat True as 1, as Python's == would."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def schema_errors(value: Any, schema: Any, path: str = "$") -> list[str]:
    """All violations of `schema` by `value` (empty list means valid)."""
    if schema is True:
        return []
    if schema is False:
        return [f"{path}: no value is allowed here"]
    errs: list[str] = []
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, n) for n in names):
            errs.append(f"{path}: expected {' or '.join(names)}, got {_type_name(value)}")
            return errs  # the keywords below assume the right type
    if "enum" in schema and not any(_json_equal(value, e) for e in schema["enum"]):
        errs.append(f"{path}: {json.dumps(value)} is not one of {json.dumps(schema['enum'])}")
    if "const" in schema and not _json_equal(value, schema["const"]):
        errs.append(f"{path}: must equal {json.dumps(schema['const'])}")
    if _is_number(value):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: {value} is above the maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errs.append(f"{path}: {value} must be above {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errs.append(f"{path}: {value} must be below {schema['exclusiveMaximum']}")
    if isinstance(value, str):
        n = len(value)  # code points, as JSON Schema counts
        if "minLength" in schema and n < schema["minLength"]:
            errs.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and n > schema["maxLength"]:
            errs.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errs.append(f"{path}: does not match pattern {schema['pattern']!r}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                errs += schema_errors(item, schema["items"], f"{path}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errs.append(f"{path}: missing required property {name!r}")
        for name, v in value.items():
            if name in props:
                errs += schema_errors(v, props[name], f"{path}.{name}")
            elif "additionalProperties" in schema:
                if schema["additionalProperties"] is False:
                    errs.append(f"{path}: unexpected property {name!r}")
                else:
                    errs += schema_errors(v, schema["additionalProperties"], f"{path}.{name}")
    for sub in schema.get("allOf", []):
        errs += schema_errors(value, sub, path)
    if "anyOf" in schema and not any(not schema_errors(value, s, path) for s in schema["anyOf"]):
        errs.append(f"{path}: matches none of the anyOf options")
    if "oneOf" in schema:
        n = sum(not schema_errors(value, s, path) for s in schema["oneOf"])
        if n != 1:
            errs.append(f"{path}: matches {n} of the oneOf options, needs exactly 1")
    if "not" in schema and not schema_errors(value, schema["not"], path):
        errs.append(f"{path}: must not match the 'not' schema")
    return errs


def _type_name(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    return {int: "integer", float: "number", str: "string", list: "array", dict: "object"}.get(type(v), type(v).__name__)


_FENCE = re.compile(r"^```[A-Za-z0-9_-]*\s*\n(.*?)\n?```$", re.DOTALL)


def parse_json_output(text: str) -> Any:
    """Parse model output as JSON. One surrounding Markdown code fence is
    accepted because models add it unasked; anything else must be pure JSON."""
    body = text.strip()
    m = _FENCE.match(body)
    def reject(token: str):
        raise ValueError(f"{token} is not valid JSON")

    return json.loads(m.group(1) if m else body, parse_constant=reject)


# --- graders ----------------------------------------------------------------

def grade_exact(output: str, spec: dict) -> Grade:
    a, b = output, spec["value"]
    if spec.get("strip", False):
        a, b = a.strip(), b.strip()
    if spec.get("ignore_case", False):
        a, b = a.casefold(), b.casefold()
    return Grade(True, "") if a == b else Grade(False, f"expected {spec['value']!r}, got {_clip(output)!r}")


def grade_regex(output: str, spec: dict) -> Grade:
    flags = 0
    for f in spec.get("flags", ""):
        flags |= _FLAG_BITS[f]
    if re.search(spec["pattern"], output, flags):
        return Grade(True, "")
    return Grade(False, f"pattern {spec['pattern']!r} not found in {_clip(output)!r}")


def grade_json_schema(output: str, spec: dict) -> Grade:
    try:
        value = parse_json_output(output)
    except ValueError as e:
        return Grade(False, f"output is not valid JSON ({e})")
    except RecursionError:
        return Grade(False, "output is nested too deeply to parse")
    try:
        errs = schema_errors(value, spec["schema"])
    except RecursionError:
        return Grade(False, "output is nested too deeply to check")
    return Grade(True, "") if not errs else Grade(False, "; ".join(errs[:3]) + (f" (+{len(errs) - 3} more)" if len(errs) > 3 else ""))


def load_function(ref: str, search_dir: Path | None = None) -> Callable:
    """Resolve 'module.path:function'. `search_dir` (the case file's folder) is
    put on sys.path so a project can keep its graders next to its cases."""
    module, name = ref.split(":")
    if search_dir is not None and str(search_dir) not in sys.path:
        sys.path.insert(0, str(search_dir))
    fn = getattr(importlib.import_module(module), name, None)
    if not callable(fn):
        raise ImportError(f"{ref}: {name!r} is not a function in {module!r}")
    return fn


def grade_python(output: str, spec: dict, case_vars: dict, fn: Callable) -> Grade:
    """Call fn(output) or fn(output, vars). It may return a bool, or
    (bool, reason). An exception is a failed check, not a crashed run."""
    try:
        required = [p for p in inspect.signature(fn).parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
        takes_vars = len(required) >= 2  # parameters with defaults are never filled with `vars`
        result = fn(output, dict(case_vars)) if takes_vars else fn(output)
    except (Exception, SystemExit) as e:  # a grader calling sys.exit() must not end the run
        return Grade(False, f"{spec['function']} raised {type(e).__name__}: {e}")
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], bool) and isinstance(result[1], str):
        return Grade(result[0], result[1])
    if isinstance(result, bool):
        return Grade(result, "" if result else f"{spec['function']} returned False")
    return Grade(False, f"{spec['function']} must return a bool or (bool, reason), got {type(result).__name__}")


def _clip(text: str, n: int = 80) -> str:
    return text if len(text) <= n else text[:n] + "..."


DETERMINISTIC = {"exact", "regex", "json_schema", "python"}


class GraderSetupError(Exception):
    """A grader cannot be set up (for example a Python function that will not import)."""


def load_functions(suite: Suite, search_dir: Path | None = None) -> dict[str, Callable]:
    """Import every Python grader's function up front, so a typo fails before
    any model call is paid for."""
    fns: dict[str, Callable] = {}
    for case in suite.cases:
        for spec in case.expect:
            ref = spec["type"] == "python" and spec["function"]
            if ref and ref not in fns:
                try:
                    fns[ref] = load_function(ref, search_dir)
                except Exception as e:  # import runs user code: anything can go wrong
                    raise GraderSetupError(f"cannot load grader {ref}: {type(e).__name__}: {e}") from e
    return fns


def grade_results(suite: Suite, results: list[RunResult], fns: dict[str, Callable] | None = None) -> list[JobGrade]:
    """Grade every result. `llm_judge` checks are async and graded by judge.grade_judges."""
    fns = fns or {}
    cases = {c.id: c for c in suite.cases}
    grades: list[JobGrade] = []
    for r in results:
        if r.output is None:
            grades.append(JobGrade(r.case_id, r.repeat, -1, "run", False, f"no output: {r.error}"))
            continue
        case = cases[r.case_id]
        for i, spec in enumerate(case.expect):
            t = spec["type"]
            if t == "exact":
                g = grade_exact(r.output, spec)
            elif t == "regex":
                g = grade_regex(r.output, spec)
            elif t == "json_schema":
                g = grade_json_schema(r.output, spec)
            elif t == "python":
                g = grade_python(r.output, spec, case.vars, fns[spec["function"]])
            else:
                continue
            grades.append(JobGrade(r.case_id, r.repeat, i, t, g.passed, g.detail))
    return grades


def job_passed(grades: list[JobGrade], case_id: str, repeat: int) -> bool:
    mine = [g for g in grades if g.case_id == case_id and g.repeat == repeat]
    return all(g.passed for g in mine)  # a job with no deterministic graders passes vacuously
