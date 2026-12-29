# promptcheck

Regression tests for LLM prompts. Change a prompt or a model, and promptcheck shows which cases got better, which got worse, and whether the difference is more than noise.

**Status:** early. Case files, `validate`, an async runner with the offline fake provider, SQLite storage with a response cache, the deterministic graders, the LLM judge (offline fake only) with an agreement check, paired comparison with bootstrap intervals, a self-contained HTML report, a pull-request check (command and GitHub Action), and a worked example work. Version 1 and Version 2 are feature-complete (README steps re-run from a fresh clone on 2026-12-29). Version 2 added: Anthropic and OpenAI-compatible providers work, tested only against a local imitation server (never against a live API); a provider for the emberlm server has been run against real (tiny) models, with a recorded 4-bit comparison; `promptcheck power` estimates how many cases a check needs; `promptcheck sequential` stops a comparison as soon as the answer is clear, with a false alarm rate that holds however often it looks; `promptcheck pairwise-eval` and `promptcheck pairwise` ask a judge which of two answers is better in both orders and measure position bias (offline fake judges only); `promptcheck draft-cases` turns a request log into redacted, de-duplicated draft cases. [ROADMAP.md](ROADMAP.md) tracks progress.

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
promptcheck run examples/summarizer.yaml   # second time: every job is a cache hit
promptcheck runs                           # list stored runs
```

## Graders

A job passes when every entry in its case's `expect` list passes; `run` prints PASS or FAIL with the reason per job, stores each grade, and exits 1 if any job failed or errored.

- `exact`: `value`, optional `ignore_case` (Unicode case folding) and `strip` (trim both sides).
- `regex`: `pattern`, optional `flags` (`i`, `m`, `s`). It searches; patterns use Python's `re`, so `$` also matches before a trailing newline and `\d` matches Unicode digits; use `\Z` for a strict end. The same applies to the `pattern` keyword in schemas (the specification says ECMA-262).
- `json_schema`: parses the output as JSON (one Markdown code fence that is the whole output is accepted; text around it is not; `NaN` and `Infinity` are rejected) and checks it against `schema`. The checker is hand-written and supports `type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`, `minItems`/`maxItems`, `minimum`/`maximum` (and exclusive forms), `minLength`/`maxLength`, `pattern`, `anyOf`/`allOf`/`oneOf`/`not`. Any other keyword (`$ref`, `if`, `format`, ...) is a validation error, not silently ignored.
- `python`: `function: "module:name"`. The function gets `(output)` or `(output, vars)` and returns a bool or `(bool, reason)`. The module is imported from the case file's folder, which is added to `sys.path` for the whole process (a file there named like a standard module can shadow it, and two case files sharing a module name in one process collide). Required positional parameters are counted: `(output)` or `(output, vars)`; parameters with defaults are never filled. This runs your code: only use case files you trust. An exception inside the function fails that check; a module that cannot be imported stops the run before any model call.
- `llm_judge`: `rubric` (text), optional `model` (default `fake-judge`) and `pass_score` (0 to 1, default 0.5). The judge gets the rubric, the rendered prompt and the output, and must reply with JSON `{"score": 0..1, "reason": "..."}`; the check passes when `score >= pass_score`. The first JSON object with a `score` in the reply is used, so prose or a code fence around it is fine. A judge call that fails (after the usual retries) or replies with something unusable **fails** the check with the reason; it never passes silently. Judge calls go through the response cache. Only the offline `fake-judge` exists so far: a keyword heuristic that scores the share of the rubric's words (4+ letters) found in the output, so write its rubric as a keyword list. It is fooled by negation and paraphrase on purpose; it makes the pipeline testable and says nothing about real judge models. Judge tokens and cost are not recorded yet. A malicious output could try to instruct a real judge; the prompt tells it to ignore instructions in the answer, which reduces but does not remove that risk.

## Real providers

Name the model with a prefix in the case file:

```
model: anthropic:<model name>     # Messages API; needs ANTHROPIC_API_KEY
model: openai:<model name>        # chat completions; OPENAI_API_KEY optional
model: ember:<label>              # the emberlm server (raw language model), see below
```

- **Keys** come only from environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`). They are not stored in the database, not printed (error text is scrubbed of them), and not followed to another host on a redirect. Keys are trimmed of surrounding whitespace and rejected if they contain spaces or non-ASCII characters. Requests to localhost ignore `HTTP_PROXY`. A missing key exits 2 before any call.
- **Base URLs:** `ANTHROPIC_BASE_URL` (default `https://api.anthropic.com`) and `OPENAI_BASE_URL` (default `https://api.openai.com/v1`, include the version). Point the second at a local server (llama.cpp, Ollama, vLLM, ...) with e.g. `OPENAI_BASE_URL=http://localhost:8080/v1`. Plain `http` is refused except for localhost, so a key never crosses the network in clear text. Model names after the prefix may contain colons (`openai:llama3:8b`).
- **Params** forwarded: `temperature`, `top_p`, `max_tokens` (Anthropic defaults to 1024), `max_completion_tokens` (for OpenAI models that reject `max_tokens`), `stop`. A reply cut off by the token limit fails the job ("cut off") instead of being graded as if complete. Any other key (including a typo) is an error for that job instead of being silently dropped.
- **Judges** can use the same prefixes (`model:` on an `llm_judge` check, or in a judge-eval labels file).
- **Errors:** 408/409/429/5xx and dropped or timed-out connections are retried; other 4xx and malformed replies (not JSON, no text, wrong shape) fail the job with a short reason and are not retried. Replies over 8 MB are refused.
- **Tested** against a local HTTP server that imitates each API, including malformed replies, truncated bodies, redirects and refused connections (`tests/test_http_providers.py`). **No live API call has been made**, so differences between the real services and my reading of their documentation (response fields for unusual stop reasons, tool-use blocks, streaming, which are not used) are untested. **Cache caveat:** the cache key holds the model name but not the base URL, so after pointing `OPENAI_BASE_URL` at a different server (or swapping the weights behind the same name) run `promptcheck runs --clear-cache` or use `--no-cache`, or a comparison will silently reuse the old answers. A timed-out attempt leaves its worker thread running until the 120 s socket timeout. Tokens are the provider's own counts; costs still need `--price-in` / `--price-out`.

### Local models: emberlm

`ember:<label>` talks to the [emberlm](https://github.com/NeelMawakar/emberlm) server (`POST /v1/generate`, answered as server-sent events). It is a raw
language model, so the prompt is continued as written (a `system` text goes in front of it); there is no chat template. Params: `temperature`
(0 = greedy), `top_p`, `max_tokens` (default 128 here) and `seed`; anything else is an error. No key, and plain http to localhost only. The label is
only a name, but it is in the cache key and it picks the server: `ember:fp32` uses `EMBER_URL_FP32` if set, else `EMBER_BASE_URL`, else
`http://127.0.0.1:8080`, so two servers can be compared in one database without clearing the cache as long as each gets its own label (the URL itself is not in the cache key: repoint a label and you must `--clear-cache`). Labels that map to the same variable (`q4-0`, `q4_0`) are refused. A stream that stops before its `done` event is a dropped
connection and is retried; `context_full` fails the job. The server does not report input tokens (recorded as 0); output tokens are the number of streamed token events.

`docs/results/2026-12-28-ember-fp32-vs-4bit.md` records the first comparison on real model outputs (command, hardware, date, both suites). Short version:
full precision and 4-bit weights pass exactly the same cases (27/69 on a word-completion task, 1/128 on a harder next-word task), although 3 in 4 replies differ in their
first 12 tokens, so the pass/fail check cannot see the difference that perplexity does (+1.1%). `examples/ember/make_cases.py` rebuilds the suites from Tiny Shakespeare.
The ember provider is tested against a local imitation of the stream (`tests/test_http_providers.py`) and was also run once against real `ember_server` processes (the comparison above).

## How many cases do I need?

```
promptcheck power --baseline 0.8 --drop 0.05 --repeats 1,3,5 --icc 0.5
```

simulates the same test `compare --fail-below` uses (paired percentile bootstrap, `--confidence`, fires when the whole interval is below `-X`; `--fail-below` defaults to 0 here)
and prints the smallest number of cases whose simulated power reaches `--power` (default 80%), for each repeat count, with the Monte Carlo error and the false-alarm rate at that size.
`--cases N` reports the power of a given size instead. A normal-approximation formula gives the starting guess and is printed beside the simulated answer.
Example (2026-12-28, 4 vCPU Xeon, `--sims 100 --resamples 300`, about 5 s): a drop of 0.10 from 0.80 with `--icc 0.5` needs 188 cases at 1 repeat and 59 at 3.

**Assumptions you must check** (they change the answer a lot): `--icc` is how much of the pass/fail variation is between cases rather than between repeats (1 = every case always passes or always fails, so repeats add nothing; 0 = every case has the same chance, so repeats are as good as cases). I do not know yours; the default 0.5 is a guess, and `promptcheck flaky` estimates it from a stored run. The drop is spread proportionally over all cases; a drop that hits only a few cases needs more. Bootstrap resamples default to 500 here (10,000 in `compare`), which only adds noise to the simulation. Checked by simulation in `tests/test_power.py`: with no drop the rule fires 1.7%, 2.7% and 3.2% of the time at 20, 50 and 150 cases (600 simulated suites each, baseline 0.8, icc 0.5, error about 0.5 to 0.7 points), near the nominal 2.5% one-sided rate.

## Flaky cases

```
promptcheck run suite.yaml     # with `repeat: 5` or so on the cases
promptcheck flaky 7            # 7 = the run id
```

Lists every case whose repeats both passed and failed, with a Wilson 95% interval for its pass rate (so "2 of 3" visibly says little), and the share of cases that disagreed with themselves. `--all` also lists stable cases; `--max-flaky 0.2` exits 1 when more than 20% are flaky.

It also estimates the intraclass correlation (ICC): the share of pass/fail variation that is between cases rather than between repeats of one case (one-way ANOVA estimator, unbalanced form, bootstrap interval over cases). Feed it to `promptcheck power --icc`. Checked in `tests/test_flaky.py`: on data generated with a known ICC (0.1, 0.5, 0.9; 2 and 5 repeats; 400 cases) the estimate lands within 0.1 and the interval contains the truth.

Limits: a case that always agrees is not "stable", only "not seen to disagree" (a case failing 5% of the time shows no disagreement in 5 repeats 77% of the time); the ICC is undefined when nothing varies and rough below about 20 cases; errored jobs count as failures, so an outage looks like flakiness; runs are judged one at a time, not pooled.

## Stopping early

```
promptcheck sequential baseline.yaml new.yaml --tolerance 0.05 --alpha 0.05
```

Runs the cases both files share in a random order, a few at a time (`--batch`), and stops as soon as the evidence is decisive: **regression** (the mean pass rate fell by more than `--tolerance`; exit 1), **safe** (it did not; exit 0) or **undecided** after every case (exit 0, and not evidence of no change). Both runs are stored, so `promptcheck compare` can describe them afterwards.

Why not just rerun `compare` after every case? Checking an ordinary interval repeatedly and stopping at the first decisive one inflates false alarms. The test here (a betting test, `sequential.py`, after Waudby-Smith & Ramdas 2024) keeps `--alpha` as a bound on a wrong stop *at any time at once*. Simulated in `tests/test_sequential.py` and by `python -m promptcheck.sequential` (fixed seed, prints these rows; 100 or 50 made-up cases, Python 3.13, 4-core CPU, 2026-12-28):

| Situation (changes in pass rate, tolerance) | Result |
| --- | --- |
| mean exactly on the tolerance (-0.10 vs 0.10), 2000 random orders, 100 cases | wrong stops 0.2%; 99.9% ran all cases |
| mean 0 vs tolerance 0, same | wrong stops 0.4% |
| drop of 0.20 vs tolerance 0.10 | "regression" in 100% of orders, mean 59.6 of 100 cases |
| drop of 0.02 vs tolerance 0.10 | "safe" in 100%, mean 62.6 of 100 cases |
| drop of 0.30 vs tolerance 0.05 | "regression" in 100%, mean 29.7 of 100 cases |
| 50 cases, mean 0, naive rule: bootstrap rerun after every case from case 10, 300 orders | wrong stops 19.7% (nominal 5%) |
| same suite, the sequential test, 2000 orders | no wrong stops in 2000 orders |

Limits: it is conservative (it rarely stops when the truth is near the tolerance, which is the price of the guarantee); the claim is about *this suite's own* mean change, not cases you might add later; the numbers are from made-up populations, not real model runs; judge-graded cases go through the same grading code as `run` but have no test here. Both runs are stored only when the sequence ends (nothing is saved if it is interrupted), without cost figures, and they include up to `--batch`-1 cases run after the one that stopped the test, so `compare` on them sees `cases run`, not `cases examined`.

## Storage and cache

`run` records every run and job result in a SQLite file (`.promptcheck/promptcheck.db`, override with `--db`; the folder is git-ignored). Each result keeps output, error, attempts, seconds, tokens, cost and whether it came from the cache.

- **Cache key:** a hash of model, system prompt, rendered prompt, params and the repeat number. Change any of them and it misses. The key does not include the provider implementation, so after upgrading promptcheck or switching a date-pinned model alias, run `promptcheck runs --clear-cache`. The repeat number is in the key so `repeat: 3` gives three samples, not one answer three times.
- Only successful responses are cached. `--no-cache` always calls the provider (the run is still recorded); `promptcheck runs --clear-cache` empties the cache.
- **Cost:** promptcheck ships no price table. Pass `--price-in` and `--price-out` (dollars per million tokens) and it multiplies. Cache hits cost $0 but keep their token counts. The fake provider's tokens are word counts, not real tokens.
- An unreadable file or a database from a newer schema version , or a SQLite file that holds other tables, is refused with an error rather than modified. A run interrupted with Ctrl-C is removed from the store.

## Can you trust the judge?

```
promptcheck judge-eval examples/judge/labels.yaml [--min-kappa 0.6]
```

The label file holds a `rubric`, optional `model` and `pass_score`, and `items` with `id`, `input`, `output` and a human `human: pass|fail`. The command runs the judge on every item and prints the confusion matrix, accuracy with a bootstrap interval, the accuracy of always guessing the majority label (the number to beat), Cohen's kappa (agreement beyond chance; 1 is perfect, 0 is chance, undefined if everything is one class) and the ids where judge and human disagree. A judge call that fails counts as a fail verdict and is noted. `--min-kappa` exits 1 below the threshold. Fewer than 30 items prints a warning.

Measured on the shipped file with the offline fake judge (`promptcheck judge-eval examples/judge/labels.yaml`, 2026-12-14): 24 items, accuracy 0.792 (CI 0.625 to 0.958), majority baseline 0.542, kappa 0.589; it disagrees with the human on items 7 and 24 (paraphrase, negation-like wording it cannot read) and 14, 15, 16. These numbers describe a keyword heuristic on 24 hand-written items, not any real model.

## Which of two answers is better? (pairwise judge)

```
promptcheck pairwise-eval examples/judge/pairs.yaml [--min-kappa 0.6] [--max-contradictions 0.1]
promptcheck pairwise cases.yaml RUN_A RUN_B --criterion "..." [--model M]
```

Models shown two answers often lean towards the one in a particular slot. So every pair is judged **twice, once in each order**, and the two verdicts are combined cautiously: a pair has a winner only when both orders pick the same answer; otherwise it is a tie. The judge replies with `{"winner": "1" | "2" | "tie", "reason": "..."}`; verdicts are mapped back to the pair's own answers (`a`, `b`, `tie`).

`pairwise-eval` takes a label file (`criterion`, optional `model`, and `items` with `id`, `input`, `a`, `b` and a human `human: a|b|tie`) and prints: the confusion matrix of human against combined verdict, accuracy with a bootstrap interval and the majority baseline, three-class Cohen's kappa, accuracy of each single order, **position lean** (+1 always picks the first slot, -1 the second, 0 neither; with an interval) and the **contradiction rate** (pairs where each order picked a different answer, with an interval). A failed or unusable judge call leaves that pair out of every figure and is noted. `--max-contradictions` and `--min-kappa` exit 1 when the judge is not trusted.

`pairwise` takes the case file and two stored runs (same cases) and judges each case and repeat of run A against run B, in both orders, then prints B's score (win 1, tie 0.5, loss 0, averaged per case) with a bootstrap interval; 0.5 means no preference. Cases are the unit, as in `compare`. It needs a judge model: only offline fakes exist so far (`fake-pair`, `fake-pair-lazy`); real models work through the same `anthropic:` and `openai:` prefixes but were not tried here.

Measured on `examples/judge/pairs.yaml` (24 original pairs, offline fake judges, `promptcheck pairwise-eval`, 2026-12-29, x86-64, 4 cores). The fake judge `fake-pair` ignores position and counts rubric keywords: accuracy 0.875 (CI 0.750 to 1.000), majority baseline 0.542, kappa 0.788, 0 contradictions, lean 0. `fake-pair-lazy` is built to favour the first slot unless the second answer is clearly better: lean +0.125, 3 of 24 pairs contradict themselves, and its accuracy from a single order is 0.750, but the combined verdict is back at 0.875. That last number is a property of this constructed judge and 24 pairs, not a finding about real models. Both fakes miss the same three items (22 to 24), where the human prefers a paraphrase to keyword stuffing.

## Cases from a log

```
promptcheck draft-cases requests.jsonl --out drafts.yaml [--count 20] [--prompt "Answer: {{input}}"] [--field input] [--output-field output]
```

Turns a JSON Lines log (one object per line, the request text in one field) into a case file of drafts. In this order, so nothing sensitive reaches a later step or the file:

1. **Read.** Lines that are not JSON, lack the field, are empty or are longer than `--max-chars` (2000) are counted and skipped, not fatal.
2. **Redact.** Emails, URLs, API keys and tokens, card numbers (a Luhn-valid run of 13 to 19 digits, even with other digits stuck to it), IBANs (upper case), US social security numbers, IP addresses (IPv4 and full IPv6), phone numbers (any run of 9 or more digits, so long order and tracking numbers are blanked too; 7-digit local numbers are not found), and names (capitalised, Latin letters) given after "my name is" or "name:" become placeholders such as `[EMAIL]`. The summary prints counts per kind, never the values. **This is pattern matching.** It does not find other names, street addresses or anything written in words, so read every draft before committing it.
3. **Remove near-duplicates.** Each text becomes a set of word 3-grams (lower-cased, digit runs read as `0`, so requests differing only in an order number match). A 128-value MinHash signature estimates Jaccard similarity (Broder 1997); locality-sensitive hashing (32 bands of 4 values) finds candidate pairs without comparing everything with everything; a candidate joins a cluster when its estimated similarity to the cluster's first request is at least `--threshold` (0.8). Very short requests share few 3-grams, so one changed word can keep two apart.
4. **Pick a varied sample.** Greedy farthest-point selection (Gonzalez 1985) from one request per cluster: start from a seeded random one, then repeatedly add the request least similar to everything chosen so far. Cluster sizes are kept as a comment ("seen 38 times"), but the sample is not weighted by them: the aim is coverage, not the log's mix.
5. **Write.** The file refuses to overwrite without `--force`, is loaded back through the normal validator before the command reports success (an invalid file is deleted), and every case gets a placeholder check (`\S`, any non-empty reply) that you must replace. A logged reply (`--output-field`) is kept, redacted, as a comment.

Try it: `promptcheck draft-cases examples/logs/sample.jsonl --out /tmp/drafts.yaml --count 8` on the shipped file of 120 invented requests (12 templates, made-up data, CC0) reads 120 lines, redacts 21 emails, 8 names and 13 phone numbers, folds 107 near-duplicates into 13 distinct requests and writes 8 cases (2026-12-29). That is a check that the pipeline does what it says on data built to have duplicates, not a measure of how well it works on real logs.

## Comparing runs

```
promptcheck run examples/summarizer.yaml      # run 1 (baseline)
# ...edit the prompt, then:
promptcheck run examples/summarizer.yaml      # run 2
promptcheck compare 1 2 [--fail-below 0.05]
```

Each case's score is its pass rate over its repeats (an errored job is a failure). Cases are paired by id; `compare` lists the improved and regressed ones, names any case present in only one run (they are not compared), and reports the mean change in pass rate with a percentile bootstrap interval (`--confidence`, default 0.95; `--resamples`, default 10000; `--seed`, default 0, so output is reproducible). The unit of resampling is the case. "Improved" and "regressed" are per-case labels from raw pass rates; the interval, not the label, tells you whether the overall change is more than noise. With few cases the interval is wide: with 2 cases it can only be one of a handful of values. `--fail-below X` exits 1 when the whole interval lies below `-X`. Runs should use the same case ids; comparing runs of different prompts is the point, comparing different suites is allowed but only shared ids count. Exit code 2: unknown run or no shared cases.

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

Grader types: `exact`, `regex`, `json_schema`, `python` (`module:function`), `llm_judge`. `validate` reports every problem at once with its line, for example an unknown grader, a duplicate id, a prompt variable a case does not define, or an invalid regular expression. 

## Running

`promptcheck run FILE` executes every case (times its `repeat`) against the provider named by `model`. `model` is `fake`, `anthropic:<model>`, `openai:<model>` or `ember:<label>` (see Real providers below). `fake` replies `echo: <prompt>` unless `params.fake_response` says otherwise, and `params.fake_latency` simulates slowness. Options: `--concurrency` (default 4), `--retries` (extra attempts, default 2), `--timeout` (seconds per attempt, default 30), `--backoff` (base delay; retry n waits `backoff * 2**(n-1)`, default 0.5).

Rate limits (waiting at least the server's `Retry-After`, capped at 300 s), timeouts, 5xx and dropped connections are retried; other provider errors are not. A job that still fails is reported with its error and does not stop the others. Exit codes: 0 all jobs succeeded, 1 at least one job failed, 2 the case file is invalid or the options/model are unusable (a broken setup, not a prompt failure). Outputs are printed JSON-escaped on one line. `RunResult.seconds` is wall time and includes waiting for a slot and backoff, not pure provider latency.

## HTML report

```
promptcheck compare 1 2 --html report.html
```

Writes one file with the same numbers as the terminal output plus, for every paired case, each repeat's output as a word-level diff from run A to run B and the result of every check in both runs. Regressed cases come first, then improved (both open), then unchanged (collapsed). The file has inline CSS, no JavaScript and no external requests (a Content-Security-Policy tag forbids them), and every model output, case value and grader message is HTML-escaped, so it is safe to open or attach to a CI run. The diff compares at most 1500 words of the changed region per side and says so when it cuts.

## Checking pull requests

```
promptcheck pr-check examples/summarizer.yaml --base origin/main --fail-below 0.05 --html report.html
```

Runs the case file as it was at the merge base with `--base` (extracted from git, so the base's own prompts and grader modules are used) and as it is now, into one database, then compares the two runs exactly like `compare`. Exit 1 when the whole 95% interval of the change in pass rate is below `-fail-below`, so one flaky case among many does not fail a pull request but a broad drop does. Exit 2 (also a failure) when a run cannot complete, for example a case file that no longer validates. A case file that does not exist at the merge base passes with a note. Only the offline `fake` provider exists, so today this checks prompt and grader changes against the fake model; it is the plumbing a real provider will use.

The same thing as a GitHub Action (`action.yml` in this repository):

```yaml
# .github/workflows/promptcheck.yml in your repository
on: pull_request
permissions:
  contents: read
jobs:
  promptcheck:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0          # the merge base must be available
      - uses: NeelMawakar/promptcheck@main
        with:
          cases: prompts/cases.yaml
          fail-below: "0.05"
```

It writes a summary to the job summary and uploads the HTML report as an artifact. Case files can run Python graders, so use `pull_request` (no secrets, read-only token on forks), not `pull_request_target`. The Action's YAML is checked by tests, and `pr-check` is tested against real temporary git repositories, but the Action itself has not been run on a GitHub runner yet.

## Worked example: support-ticket triage

Everything runs offline, from a fresh clone, in well under five minutes.

```
git clone https://github.com/NeelMawakar/promptcheck && cd promptcheck
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
promptcheck run examples/tickets/v1.yaml     # run 1: 12/20 pass
promptcheck run examples/tickets/v2.yaml     # run 2: 18/20 pass
promptcheck compare 1 2 --html report.html   # open report.html in a browser
```

`examples/tickets/` holds twenty invented support tickets (original text, CC0) that must be answered with JSON like `{"category": "billing", "urgent": false}`, in two versions of the prompt. Each case is checked for a well-formed reply (JSON schema) and for the labelled answer (exact match).

**The "model" is a scripted stand-in.** The `fake` provider's `fake_rules` parameter is an ordered list of regex-to-reply rules, matched against the prompt. Version 2's rules are a different script, written so the example shows every kind of outcome; nothing here says anything about how real models respond to prompt wording, and the 12/20 and 18/20 are not benchmark results. What the example does show is the tool working: version 2 fixes seven cases (urgent tickets and keyword collisions such as "login page freezes"), breaks one (`t15`, an invoice error now routed to `bug`), and still fails `t12` because its urgency rule does not know "ASAP". `compare` reports 7 improved, 1 regressed, 12 unchanged, mean change +0.300 with a 95% interval of [+0.050, +0.550], and the HTML report shows the diff for `t15` first. Swapping the two versions makes `compare --fail-below 0.04` exit 1. These numbers are pinned by `tests/test_example.py`.

To try the pull-request check, commit `v1.yaml` on a branch, edit it, and run `promptcheck pr-check examples/tickets/v1.yaml --base main`.
