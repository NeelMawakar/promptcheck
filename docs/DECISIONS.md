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
