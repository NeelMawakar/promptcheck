# emberlm: full precision against 4-bit weights, through promptcheck

First comparison in this project that was run against a real (if tiny) language model rather than a script.

## Setup (everything below was run on 2026-12-28)

- Hardware: 4 vCPU Intel Xeon @ 2.60 GHz cloud VM, no GPU.
- Model: emberlm `small` (6 layers, dim 192, 2.8 M parameters, 512-token byte-pair vocabulary), trained by
  `python -m reference.build` in emberlm at commit `53cadaa`, PyTorch 2.16.0 (PyPI wheel, run on CPU), 1500 steps in 730 s,
  last-batch train loss 1.93, held-out loss 3.014 (perplexity 20.4 by the training script's own windows).
  Training is not reproducible bit for bit, so you will not get this exact model.
- Servers: `ember_server small.emb tokenizer.bin --port 9001 --bits 0 --threads 1` and the same with
  `--port 9002 --bits 4`, Release build.
- Suites: `examples/ember/*.yaml`, written by `examples/ember/make_cases.py` from the first 95% of Tiny Shakespeare
  (the text the model trained on). `temperature: 0` (greedy), `max_tokens: 12`, one repeat, `--concurrency 1`.
  - `next-word` (128 cases): the prompt is a line without its last word; pass if the reply starts with that word.
  - `word` (69 cases): the prompt stops 3 letters before the end of the last word; pass if the reply starts with those 3 letters.
  - `word` was added after `next-word` came back at 1 of 128 for both models (a floor effect that cannot distinguish anything).
    Its rule was fixed before it was run, and both results are reported.
- Commands:

```
EMBER_URL_FP32=http://127.0.0.1:9001 EMBER_URL_Q4=http://127.0.0.1:9002 \
  promptcheck run examples/ember/word-fp32.yaml --concurrency 1     # then word-q4.yaml, and the same for next-word
promptcheck compare <run fp32> <run 4-bit>
```

## Results

| suite | full precision | 4-bit | paired change (95% bootstrap CI) | outputs that differ (12 tokens) |
|---|---|---|---|---|
| next-word | 1 / 128 | 1 / 128 | +0.000 [+0.000, +0.000] | 95 / 128 |
| word | 27 / 69 | 27 / 69 | +0.000 [+0.000, +0.000] | 50 / 69 |

Perplexity on the held-out last 5% (`ember_eval --quant 0` and `--quant 4`, which windows the text differently from the training script, 28,439 scored tokens, deterministic): 19.731 at full precision, 19.941 at 4 bit
(+1.1%). Weights: 11.0 MB against 2.1 MB.

These numbers come from one session whose run database was not committed, so they can be reproduced but not
inspected. "Outputs that differ" means the stored reply strings are not byte-identical. The suites were rebuilt once
during review (the `word` suite dropped 4 cases whose last word contains an apostrophe or hyphen, so its stem was wrong)
and everything above is from the rerun. Both models were tested on text they trained on (the model is heavily overfit:
train loss 1.93, held-out 3.01), so these suites measure memorisation, and the pass check is a prefix match.

## What to take from it

- **Task success did not change**, case by case: the same cases passed and the same cases failed. The interval is exactly zero
  because no case moved, not because the sample is large. With 69 cases and 27 passes, a drop of a few cases would also have
  been inside the noise, so this says "no large difference on this task", not "no difference".
- **The outputs did change**: about three quarters of the 12-token replies differ between the two models. The pass/fail check
  on the first few characters is simply insensitive to those differences. A check that compared the whole reply, or the model's
  probabilities, would have seen them; perplexity does, and moved by 1.1%.
- **Speed**: the 4-bit server's summed per-request time was about 1.7 to 1.8 times the full-precision one (304 s against 169 s
  on `next-word`, 86 s against 50 s on `word`, summed `seconds` per request from the run database (wall time per call, includes any retry; there were no errors), concurrency 1, one run each, not repeated),
  so 4-bit was slower here, the same direction as emberlm's own benchmark (0.73x speed for 4-bit). Timing on this VM varies by 10 to 20% between runs, and this
  is one run, so only the direction should be trusted.
- The model is a 2.8 M parameter toy trained for 7 minutes. Nothing here says how 4-bit weights behave on a real model.
