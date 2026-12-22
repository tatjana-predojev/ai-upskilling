# Monitoring and drift (Phase 4, step 4)

Four scenarios of simulated traffic were sent to the router running on the laptop (real CPU encoder,
`qwen-sft` on Modal vLLM for escalations, concurrency 4, tracing off). Documents are `test` rows outside
the golden set and the LLM sample, and no document appears in two scenarios. `baseline` is a random draw;
`class_shift` has five classes (one from each of the five largest queues) making up half of the 500
documents; `language_shift` is German only (361 documents: the pool has no other minority language with
500, and English is already 55% of it); `noisy` keeps the first 20% of each text and applies OCR-like
substitutions and dropped characters. The reference class mix is the encoder's predictions on the LLM
sample; the confidence and abstention rules compare with the `baseline` window. Request logs and this
page hold no document text. One run, seed 0.

<!-- tables:start -->
Alert rules (`monitoring/alerts.json`): PSI over queues above 0.2; PSI over classes above 0.4; abstention above 2 times the baseline's (baseline raised to at least 1%); mean encoder confidence more than 0.05 below the baseline's.

| window | n | errors | PSI queues | PSI classes | mean conf | escalated | abstained | p95 ms | USD / 1,000 | alerts |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| reference (LLM sample, offline) | 1000 | 0 | 0 | 0 | 0.986 | 2.9% | 2.2% | | | |
| baseline | 500 | 0 | 0.008 | 0.233 | 0.988 | 2.2% | 1.2% | 2401 | 0.0324 | none |
| class_shift | 500 | 0 | 0.080 | 0.762 | 0.991 | 1.4% | 0.6% | 2416 | 0.0331 | psi_class |
| language_shift | 361 | 0 | 0.037 | 0.275 | 0.986 | 2.5% | 2.2% | 2076 | 0.0300 | none |
| noisy | 500 | 0 | 0.018 | 0.280 | 0.906 | 22.0% | 8.6% | 1214 | 0.0153 | abstention, confidence |

Share of documents by encoder confidence:

| window | 0-0.5 | 0.5-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-0.95 | 0.95-0.99 | 0.99-1 |
|---|--:|--:|--:|--:|--:|--:|--:|
| baseline | 0.2% | 0.6% | 0.6% | 0.8% | 0.8% | 13.6% | 83.4% |
| class_shift | 0.0% | 0.4% | 0.8% | 0.2% | 1.0% | 8.2% | 89.4% |
| language_shift | 0.6% | 0.6% | 0.3% | 1.1% | 1.4% | 15.0% | 81.2% |
| noisy | 7.2% | 6.0% | 4.0% | 4.8% | 5.2% | 19.6% | 53.2% |

<!-- tables:end -->

## Which signal caught which shift

| scenario | caught by | not caught by |
|---|---|---|
| `baseline` | nothing, as intended | |
| `class_shift` | PSI over classes (0.762 against the 0.4 limit) | PSI over queues (0.080): the five classes come from five different queues, so the queue mix barely moves. Confidence, escalation and abstention did not move either (the encoder is as sure on these classes as on the rest). |
| `language_shift` | **nothing** | PSI (queues 0.037, classes 0.275, both inside baseline noise), confidence (0.986 against 0.988) and abstention (2.2% against a limit of 2.4%). |
| `noisy` | mean confidence (0.906, a drop of 0.082) and abstention (8.6% against a limit of 2.4%) | PSI: the corruption does not change which classes the encoder predicts (queues 0.018, classes 0.280). |

- **Confidence did catch the noisy traffic**, and so did the escalation and abstention rates. 22% of
  noisy documents fell below the 0.9 confidence threshold, against 2.2% at baseline, and 8.6% ended in
  human review, against 1.2%. Mean confidence alone fell by 0.082, well past the 0.05 rule.
- **Label-mix PSI and confidence see different things.** PSI catches a change in what arrives, confidence
  and abstention catch a change in how well the encoder reads it. Neither catches the other's shift, so
  the alert set needs both.
- **The language shift went unseen, and it is the instructive miss.** The encoder is multilingual and
  handles German as well as English, so no model-side signal moves, and German documents have the same
  class mix as the pool. A language shift that does not hurt the model needs no alert for quality, but
  if you wanted to know about it the log would have to record the language, which it deliberately does
  not (it has no text and no text-derived field beyond the length). That is a gap to fill by choice, not
  an accident.
- **The abstention rule was a near miss on `language_shift`** (8 documents, 2.2%; 9 would have crossed
  2.4%). With 6 abstentions in the baseline window the rule is fragile at this size, which is why the
  baseline is floored at 1%. Treat it as undecided, not as a proven miss.

## Choices and caveats

- **Class PSI has its own threshold, 0.4.** With 60 classes and 500 against 1,000 documents, an
  unshifted window already has an expected PSI of about 0.18, and the `baseline` window measured 0.233,
  above the usual 0.2. The 0.4 limit is 0.2 plus that expected noise, rounded up, and was set from the
  sample sizes before the replay. The queue rule stays at 0.2 (9 queues, expected noise about 0.02;
  `baseline` measured 0.008). A first run with queue PSI alone missed `class_shift`, which is why the
  class rule was added; the scenarios and the data were not changed.
- **The baseline for the confidence and abstention rules is the `baseline` window itself**, so those two
  rules cannot fire on it. The offline reference row (the LLM sample through the Step 1 simulation: mean
  confidence 0.986, 2.2% escalated, 2.2% abstained) agrees with it, which is the only independent check
  here.
- **Latency and cost are the laptop's, not the deployed router's.** p95 is the server-side time at
  concurrency 4, so it includes waiting for the encoder lock; the noisy window is faster (texts are a
  fifth as long) and cheaper per document even though 22% of it was escalated, because the encoder's CPU
  time dominates the cost. Cost is per 1,000 documents on the same busy-time basis as `results/router.md`.
- **Small windows.** 500 documents per window (361 for German), one seed. Differences of a few documents
  decide the abstention rule; the confidence and class-PSI results are far from their limits.
- The scenarios are simulated from the same dataset, not production traffic.

![PSI per scenario](figures/monitoring_psi.png)

![Encoder confidence per scenario](figures/monitoring_confidence.png)

Replay: `uv run monitoring/replay.py --url http://127.0.0.1:8000`, then
`uv run monitoring/report.py --log logs/monitoring_requests.jsonl`. The run used about 18 minutes of an
L4 (about US$0.2) for `qwen-sft` and no OpenAI calls.
