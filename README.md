# promptcheck

Regression tests for LLM prompts. Change a prompt or a model, and promptcheck shows which cases got better, which got worse, and whether the difference is more than noise.

**Status:** designed, not built yet. [ROADMAP.md](ROADMAP.md) tracks progress.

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
