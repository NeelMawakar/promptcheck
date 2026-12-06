# Roadmap

Work goes in order. Each item ships with tests and documentation. The project is finished when everything under "Version 1" is checked.

## Version 1

- [ ] **Foundation.** Package, command line, CI, case file format with clear validation errors.
- [ ] **Runner.** Async execution with concurrency limits, retries, timeouts, and the offline fake provider.
- [ ] **Storage and cache.** Runs, outputs, tokens and cost in SQLite. Cached responses keyed by the full request.
- [ ] **Deterministic graders.** Exact, regex, JSON schema and Python function.
- [ ] **Comparison.** Paired per-case results between two runs with bootstrap confidence intervals, checked against known distributions.
- [ ] **LLM judge.** A rubric grader, plus a command that measures its agreement with human labels.
- [ ] **HTML report.** One self-contained file showing improved, regressed and unchanged cases with output diffs.
- [ ] **GitHub Action.** Compare a pull request with main and fail on a regression beyond the threshold.
- [ ] **Worked example.** A small original dataset that runs offline from a fresh clone in under five minutes.

## Later

- [ ] More providers
- [ ] Case generation from production logs
