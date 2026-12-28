# Decisions

## Case files: validate the YAML node tree, not just the parsed data
Plain `yaml.safe_load` loses line numbers. We compose the node tree, build the Python value from it, validate the value, and look up each error's path in the node tree to get its line. Cost: a little path-walking code. Benefit: errors point at the exact line, and all of them are reported in one run instead of one at a time.

## Strict keys
Unknown keys, unused variables and duplicate ids are errors. A typo such as `expcet:` would otherwise silently produce a case with no checks.

## Few dependencies
Only PyYAML at runtime. Validation is hand-written rather than using a schema library, because the cross-field rules (prompt variables vs case vars) do not fit JSON Schema well.

## Runner: a concurrency slot is held per attempt, not per job
If a job kept its slot while backing off, a few rate-limited jobs could idle every slot. Holding the slot only during the provider call keeps throughput up; a test checks that another job runs during a backoff. Trade-off: a retrying job can wait behind others for a new slot, so its wall time is less predictable.

## Runner: what is retried
Timeouts and `ProviderError(retryable=True)` (rate limits, overload) are retried with exponential backoff. Other provider errors and unexpected exceptions are not: a bad key will not fix itself, and retrying a bug hides it. Each job's failure is recorded and never aborts the run. Backoff has no jitter yet; it matters only with many parallel clients hitting one rate limit, and can be added with the real providers.

## Fake provider
Deterministic, with token counts estimated by word count. These counts are for tests and demos only and are not real token costs.

## Review fixes
Duplicate YAML keys are rejected (PyYAML would silently keep the last, dropping checks). The attempt deadline uses `asyncio.wait`, not `wait_for`, so a `TimeoutError` raised by a provider is a normal, non-retried error rather than being mistaken for our deadline. Backoff is capped at 300 s and timeouts/backoff must be finite. Known gaps: grader option values (e.g. `ignore_case`) and `params` values are not type-checked, and `{{a-b}}` is not recognised as a placeholder.

## Cache key includes the repeat number
Repeats exist to measure run-to-run variance. If the key were only the request, repeat 2 and 3 would hit repeat 1's cached answer and every case would look perfectly stable. So `Request.sample` (the repeat index) is part of the fingerprint. Trade-off: a case with `repeat: 5` makes five calls on the first run, as intended, and none afterwards.

## SQLite, synchronous, one table per concern
Runs, results and cache are plain tables; stored results are written in one transaction when a run finishes. SQLite calls run on the event loop thread because they take microseconds next to a model call, which avoids thread and connection-sharing issues. Trade-off: a crash mid-run loses that run's results (the cache entries already written survive, so rerunning is cheap). Concurrent identical requests can both miss and both call the provider; with samples in the key this only happens for genuinely duplicate cases.

## No built-in price table
Prices change and a stale table would silently produce wrong cost figures, so cost comes from user-supplied `--price-in/--price-out`. Cache hits are recorded as cost 0 with their original tokens.

## Own JSON Schema subset, strict about the rest
Using the `jsonschema` library would add a dependency and hide the logic; the full specification (`$ref`, `format`, dialects) is far larger than what output checking needs. We implement a documented subset and reject unknown keywords when the case file is validated. The alternative, ignoring them, makes a check that looks strict silently pass. Booleans are never numbers and `1` never equals `true` in `enum`/`const`, unlike Python's `==`.

## A grader that crashes is a failed check
A Python grader raising, or returning a non-bool, fails that job with the reason. It does not abort the run: one bad edge case should not hide the other results. But an import error is a setup error, found before any model call so no money is spent on a run that cannot be graded.

## Errored jobs fail
A job with no output (timeout, provider error) records one failed grade at index -1 instead of being skipped, so pass rates cannot be inflated by dropping failures.

## Comparison: resample cases, percentile bootstrap, no per-case p-values
The statistic is the mean of per-case pass-rate differences, and the bootstrap resamples cases (not individual repeats), because repeats of a case are correlated and the cases are the sample of "inputs we care about". We use the plain percentile interval: it is simple to explain and tested against known distributions (normal-theory width, binomial width, about 95% coverage at n=30). It undercovers slightly for small n; BCa would fix that but needs a jackknife and is harder to justify to a reader. Per-case labels (improved/regressed) are raw differences without a test, because a per-case test needs many repeats; the overall interval is where noise is accounted for. The RNG is seeded (default 0) so CI results do not flake; the trade-off is that the seed is a hidden degree of freedom, so it is a flag. An errored job counts as a failure rather than being dropped, so an outage reads as a regression instead of vanishing.

## LLM judge: fail closed, JSON verdict, kappa not just accuracy
The judge returns a numeric score and a reason as JSON, thresholded by `pass_score`; a score keeps the information that a yes/no would throw away and lets the owner tune strictness without rewriting the rubric. Any judge failure (provider error, no JSON, score out of range or not a number) fails the check with the reason. Failing closed means an outage shows up as a regression instead of a silent pass; the cost is that a flaky judge makes runs noisy, which the agreement command is there to expose. Judge calls reuse the runner's retry and timeout code (`complete_with_retries`, extracted for this) and the response cache. Agreement is reported as accuracy and Cohen's kappa next to the majority-class baseline, because on imbalanced labels accuracy alone rewards a judge that always says "pass". The only judge is an offline keyword heuristic, which is wrong in realistic ways (negation, paraphrase) on purpose, so the agreement tooling is exercised on a judge that actually disagrees with humans. Known gaps: judge tokens and cost are not stored; the judge is not told the case's other variables beyond the rendered prompt.

## HTML report: static file, own diff, `compare --html`
The report is a flag on `compare` rather than a new command, so the numbers in the file and in the terminal come from one computation. It has no JavaScript (native `<details>` collapses sections) and a CSP meta tag, which makes "self-contained and safe to attach to CI" something the browser enforces rather than a promise. Diffs are word-level and use my own longest-common-subsequence table after trimming the shared head and tail. I first used `difflib.SequenceMatcher`; a test with 50,000 repeated words ran for minutes, because it degrades badly on repeated tokens. The DP is O(n*m) whatever the content, so it is capped at 1500 words per side of the changed region, and the report says when it cut. Trade-off: a very long, heavily rewritten output only gets its start compared.

## Pull-request check: compare against the merge base, test the plumbing in Python
`pr-check` does the work (git extraction, two runs, comparison) so the Action is a thin composite wrapper that is easy to read and to run locally. The baseline is `git merge-base HEAD <base>`, not the base branch tip: otherwise commits that landed on main after the branch was cut show up as regressions or improvements of the pull request. The base tree is extracted with `git archive`, skipping entries that escape the folder, links and (on Python 3.12+) setuid bits, so its prompts and grader modules are the ones that were actually reviewed. The failure rule reuses `--fail-below`: fail only when the whole interval is below -X. This is deliberately lenient for small suites: with six cases one regression gives an interval that reaches zero, so it passes; the cost is that a few real regressions in a tiny suite can slip through, and the threshold and sample size are the user's to choose. Anything that stops a run from finishing exits 2 rather than passing. The Action passes inputs through `env:`, never by interpolating them into the script, and a test enforces that. Trade-off: I could not run the Action on a real runner here, and the repository's CI file is the only workflow I may add, so no workflow dogfoods it; the README says so.

## Worked example: a scripted fake model, said plainly
There are no real providers, no paid APIs and no keys, so the example needs a model that answers differently for two prompts. `fake_rules` (ordered regex-to-reply, first match wins) is a small, readable extension of the existing fake provider. The honest cost: the "prompt change" in the example is really a different script, so the example demonstrates the workflow and the report, not prompt engineering, and the README says that in bold rather than letting 12/20 to 18/20 read as a result. The two files duplicate the twenty cases on purpose (the case format has no includes, and adding one for a demo is not worth the surface area); a test asserts the case lists are identical so they cannot drift. The example is designed to contain one regression and one persistent failure, because a demo where everything improves would not show what the report is for. The numbers are pinned in a test, so the README cannot go stale.

## Review follow-ups
A reviewer found that pr-check's head run reused the base run's cached copy of a grader module with the same name, so a pull request that broke a grader passed. Imports are now forgotten between the two runs (`isolated_imports`), with a test. The Markdown summary escapes the suite name, which comes from the case file. Known limits: `pr-check` outside a pull_request event needs `base-ref` (the Action fails with exit 2 otherwise), and the diff cap counts words and whitespace runs, so it is about 750 words.

## Real providers: standard library, prefix routing, fail early on config
Both providers use `urllib` in a worker thread rather than an HTTP library: two POST endpoints do not justify a dependency, and the code is short enough to read in one sitting. The cost is no connection reuse or HTTP/2, which does not matter at the request rates of a prompt test suite. The model name carries the provider (`anthropic:x`, `openai:x`) so a case file says everything about where it runs, and the existing cache key (which includes the model) needs no change. Providers are built when first needed, and every model in a suite is resolved before the first call, so a missing key exits 2 immediately instead of failing every job. Safety rules are enforced in code and tests rather than documented: keys come from the environment only, are scrubbed from error text, are never sent to a redirect target (redirects are not followed at all), and are only sent over https or to loopback. Unknown params are an error: silently dropping a misspelled `temprature` would change what is measured without any sign. `Retry-After` is a floor under the exponential backoff and is capped at 300 s, so a hostile or buggy server cannot park the run for hours. Truncated bodies are detected by comparing against Content-Length, because `read(n)` returns short data without raising. Not done: streaming, tool use, provider-side rate limit budgeting (concurrency is the only throttle). Everything was tested against a local imitation, so real-service quirks are unverified.

Reviewer follow-ups: a key with a trailing newline made urllib raise an error quoting the key, so keys are now stripped, validated and every unexpected exception is scrubbed. Loopback targets bypass proxy environment variables. Replies cut off at the token limit fail rather than grade as complete. Known and documented, not fixed: the cache key omits the base URL (so switching servers needs `--clear-cache`), and a timed-out call keeps its thread until the socket timeout.
