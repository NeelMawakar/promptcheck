# Roadmap

Work goes in order. Each item ships with tests and documentation. Version 1 is complete; Version 2 is the current work.

## Version 1

- [x] **Foundation.** Package, command line, CI, case file format with clear validation errors.
- [x] **Runner.** Async execution with concurrency limits, retries, timeouts, and the offline fake provider.
- [x] **Storage and cache.** Runs, outputs, tokens and cost in SQLite. Cached responses keyed by the full request.
- [x] **Deterministic graders.** Exact, regex, JSON schema and Python function.
- [x] **Comparison.** Paired per-case results between two runs with bootstrap confidence intervals, checked against known distributions.
- [x] **LLM judge.** A rubric grader, plus a command that measures its agreement with human labels.
- [x] **HTML report.** One self-contained file showing improved, regressed and unchanged cases with output diffs.
- [x] **GitHub Action.** Compare a pull request with main and fail on a regression beyond the threshold.
- [x] **Worked example.** A small original dataset that runs offline from a fresh clone in under five minutes.

## Version 2

Target: December 28. Version 1 only talks to a fake model. Version 2 makes it useful with real ones and makes the statistics stronger.

- [ ] **Real providers.** Anthropic and OpenAI-compatible HTTP providers, the second also covering local model servers. Keys come only from environment variables and are never stored or logged. Rate limits and `Retry-After` are honored. Tested against a local HTTP server that imitates each API, including malformed replies and dropped connections; no live API calls in tests.
- [ ] **First real model run.** A provider for the emberlm server and a recorded comparison of full-precision against 4-bit weights. The first results in this project that do not come from a script, reported whatever they show.
- [ ] **Power analysis.** A command that says how many cases and repeats are needed to detect a given drop, checked by simulation.
- [ ] **Early stopping.** Stop a comparison once the answer is clear, using a method that stays valid when results are checked repeatedly. Simulations must show the false alarm rate stays within its limit.
- [ ] **Pairwise judge.** Ask which of two outputs is better, in both orders, and measure position bias and agreement with human labels.
- [ ] **Flaky cases.** Separate variation between repeats from differences between cases, and flag cases too unstable to trust.
- [ ] **Cases from production logs.** Turn a log file into draft cases: remove near-duplicates with MinHash, pick a varied sample, and redact personal data before anything is written.

## Later

- [ ] Run the GitHub Action in a separate public repository and record the result
