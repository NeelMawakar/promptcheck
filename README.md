# promptcheck

Regression tests for LLM prompts. Change a prompt or a model, and promptcheck shows which cases got better, which got worse, and whether the difference is more than noise.

**Status:** early. Case files and `promptcheck validate` work; the runner is next. [ROADMAP.md](ROADMAP.md) tracks progress.

## The problem

A prompt edit that fixes one case often breaks others. Reading a few outputs by eye doesn't catch that, and a single run can't separate a real change from randomness.

## Design

```
cases (YAML) -> runner (async, cached) -> graders -> SQLite -> comparison -> terminal, HTML report, CI check
```

- **Cases** are YAML files: inputs, plus what a good answer must satisfy.
- **Graders** are exact match, regex, JSON schema, Python function, or an LLM judge. Judges are themselves checked against human labels.
- **Repeats and statistics:** each case can run several times. Comparisons pair results by case and report a bootstrap confidence interval.
- **Cache:** identical requests are never paid for twice.
- **CI:** a GitHub Action fails when quality drops by more than a set amount.

Stack: Python, asyncio, SQLite, GitHub Actions. Providers sit behind one small interface, with an offline fake for tests and demos.

## Quick start

```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest -q
promptcheck validate examples/summarizer.yaml
```

## Case files

```yaml
name: summarizer
model: fake
prompt: "Summarize in one sentence: {{text}}"
cases:
  - id: cat
    vars: {text: "The cat sat on the mat."}
    repeat: 3                       # optional, 1 to 100
    expect:
      - {type: regex, pattern: "cat", flags: i}
```

Grader types: `exact`, `regex`, `json_schema`, `python` (`module:function`), `llm_judge`. `validate` reports every problem at once with its line, for example an unknown grader, a duplicate id, a prompt variable a case does not define, or an invalid regular expression. Graders are checked for shape here and implemented in later roadmap items.
