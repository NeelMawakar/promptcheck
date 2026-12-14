# promptcheck

Regression tests for LLM prompts. Change a prompt or a model, and promptcheck shows which cases got better, which got worse, and whether the difference is more than noise.

**Status:** early. Case files, `validate`, and an async runner with the offline fake provider work; grading, storage and comparison are next. [ROADMAP.md](ROADMAP.md) tracks progress.

## The problem

A prompt edit that fixes one case often breaks others. Reading a few outputs by eye doesn't catch that, and a single run can't separate a real change from randomness.

## Planned design (only parts of this exist yet; see Status)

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
promptcheck run examples/summarizer.yaml --concurrency 2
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

## Running

`promptcheck run FILE` executes every case (times its `repeat`) against the provider named by `model`. Only `fake` exists so far: it replies `echo: <prompt>` unless `params.fake_response` says otherwise, and `params.fake_latency` simulates slowness. Options: `--concurrency` (default 4), `--retries` (extra attempts, default 2), `--timeout` (seconds per attempt, default 30), `--backoff` (base delay; retry n waits `backoff * 2**(n-1)`, default 0.5).

Rate limits and timeouts are retried; other provider errors are not. A job that still fails is reported with its error and does not stop the others. Exit codes: 0 all jobs succeeded, 1 at least one job failed, 2 the case file is invalid or the options/model are unusable (a broken setup, not a prompt failure). Outputs are printed JSON-escaped on one line. `RunResult.seconds` is wall time and includes waiting for a slot and backoff, not pure provider latency.
