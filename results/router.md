# The routing service (Phase 4)

A document goes to the fine-tuned encoder first, running on CPU. If the encoder is unsure it is escalated to an
LLM (`qwen-sft`), and if both are unsure it goes to a human review queue. Every request is logged without its text
and can be traced, drift and cost are monitored, and prompt injection is tested and guarded against. This page is
the summary; the detail is in the step pages:

- [`cascade.md`](cascade.md): how the thresholds were chosen (offline, from cached predictions).
- [`monitoring.md`](monitoring.md): drift replays and alert rules.
- [`guardrails.md`](guardrails.md): the prompt-injection attack set, the scanner and the guards, with OWASP mapping.
- This page: the architecture, the cascade against the models alone, the deployed service, traces, the review
  queue and feedback loop, and what to monitor if the service went live.

## Architecture

```mermaid
flowchart LR
    client(["Client"]) -->|"POST /route: id and text"| checks
    subgraph router ["doc-router-api: FastAPI, encoder on CPU"]
        checks["Input checks: cut to 12,000 chars, injection scanner"] --> enc["Encoder: XLM-R, calibrated confidence and top 3"]
        enc -->|"confidence at least 0.9"| dec["Decision and guards"]
        enc -->|"confidence below 0.9"| esc["Escalation: LiteLLM call, 15 s timeout"]
        esc --> dec
    end
    esc -.-> vllm[("doc-router-vllm: Qwen3-4B + LoRA, L4 GPU")]
    dec -->|"label, queue, decision, trace id"| client
    dec --> log[("Request log: JSONL, no text")]
    dec -->|"abstain, or the LLM disagrees"| review[("Review queue: SQLite, the only place with text")]
    router -.->|"OTLP spans, no text"| langfuse["Langfuse, self-hosted"]
    review --> cli["review/cli.py: label and export"]
    cli --> feedback["Feedback set for the next encoder"]
```

| Part | Where it runs | Notes |
|---|---|---|
| Router, encoder | Modal CPU (4 cores, 8 GiB), or the laptop | proxy-token authentication on Modal |
| Escalation LLM | Modal L4 (`doc-router-vllm`), through LiteLLM | `qwen-sft`; `openai` is the alternative and was not chosen |
| Request log | JSONL on the `router-logs` Volume (Modal) or `logs/requests.jsonl` (laptop) | ids, hashes, lengths, labels, rule names; never text |
| Review queue | laptop only (`review/queue.sqlite`, git-ignored) | the Modal router has none, so no text lands on a Modal Volume |
| Traces | Langfuse on the laptop, from the laptop router | the Modal deployment does not send traces |

## The cascade against the models alone

Chosen in [`cascade.md`](cascade.md): escalate to `qwen-sft`, `t_encoder` 0.9, `t_llm` 0.9, no trust in agreement.
It was picked on the 1,000-document sample and checked on the golden set (300 documents), where it **fails** the
99% rule it was selected with: auto-routed accuracy is 97.3%. Treat it as a working point, not a proven one.

Golden set, every document through each option (the cascade rows come from the cached predictions, as in step 1):

| | correct | wrong | to human review | USD per 1,000 documents | p95 latency |
|---|--:|--:|--:|--:|--:|
| `encoder` alone | 288 (96.0%) | 12 | 0 | 0.0013 | 0.40 s |
| `qwen` alone | 218 (72.7%) | 82 | 0 | 0.0138 | 2.46 s |
| `openai` alone | 250 (83.3%) | 50 | 0 | 0.3435 | 1.15 s |
| `qwen-sft` alone (extra row) | 288 (96.0%) | 12 | 0 | 0.0194 | 3.28 s |
| **cascade** | **286 (95.3%)** | **8** | **6** | **0.0018** | **0.44 s** |

- **What the cascade buys.** Fewer documents routed wrongly than any single model (8 against the encoder's 12,
  `openai`'s 50 and `qwen`'s 82), at the price of 6 documents for a human, 2 of which the encoder alone had right.
  On the 1,000-document sample: 9 wrong against the encoder's 21, with 22 documents for review (12 of them
  the encoder had right). Both samples are small, so the golden-set gain (4 fewer wrong documents out of 300) is
  within noise, and the sample's is the set the thresholds were tuned on.
- **What it costs.** The cascade row uses the leaderboard's basis (the encoder's batched L4 seconds, `qwen-sft` at
  full load for the 3% of documents escalated), which is why the encoder alone and the cascade differ by little.
  On the deployed CPU service the figure is US$0.0234 per 1,000 documents (busy seconds, one request at a time), and
  the LLM part of that is about US$0.0006; the CPU forward pass is the rest. The comparison is therefore between
  two bases and the leaderboard column should not be set directly against the deployed figure.
- **What the cascade does not remove.** The standing cost: a warm router container is about US$0.25 per hour, and a
  warm `qwen-sft` L4 about US$0.74 per hour for the GPU alone, to serve 3% of the traffic. Letting the GPU scale to zero
  means a cold start of about 4 minutes, much longer than the 15 s escalation timeout, so documents that need the LLM
  right after an idle spell go to review (with `error: llm: ...` in the log). Escalating to `openai` instead has no
  standing cost (US$0.0112 per 1,000 documents on the sample) but missed the 99% rule on the sample.
- **Latency.** The deployed p95 is 0.66 s at one request at a time and 3.5 s with 8 in flight, because the encoder
  runs one forward pass at a time (details below).

## The deployed service

`doc-router-api` on Modal ([`router/serve_modal.py`](../router/serve_modal.py)): FastAPI, proxy auth on,
4 physical cores and 8 GiB of memory (CPU only, scales to zero). The fine-tuned encoder runs on CPU in
fp32, one forward pass at a time, loaded from the `encoder-models` Volume. A document the encoder is
unsure about goes to `qwen-sft` on the vLLM app (`doc-router-vllm`) through LiteLLM, with the prompt, schema
and label log-probability confidence of the cached predictions. Thresholds are the Step 1 operating point
(`t_encoder` 0.9, `t_llm` 0.9, [`results/cascade.md`](cascade.md)). Texts over 12,000 characters are truncated.
A failed or timed-out escalation goes to review, never to a queue. The request log holds no document text
(an id, the SHA-256, the length, predictions, decision, latency, cost, and the exception class on error).

**What the deployed numbers cover.** They were measured twice: at step 2 (2026-12-20) and again on 2026-12-22,
after steps 3 to 6, with the current code redeployed. The current image runs the guardrails (the scanner and the
top-3 guard, which add about 0.2 ms per document). Tracing and the review queue are used by the laptop router only,
so they are off on Modal. The second run also checks that the changed image builds and serves: it did, and the
results match the first.

## Run on the deployed app (2026-12-20 and 2026-12-22)

300 golden documents, `qwen-sft` server up, after an untimed warmup request. Client-side latency includes
the network. The 2026-12-22 rows are the current image (guardrails on) and are the figures used elsewhere.

| Run | Concurrency | p50 (ms) | p95 (ms) | Server-side p50 / p95 (ms) | USD per 1k docs | Route / route_llm / abstain |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-22 | 1 | 468 | 663 | 322 / 519 | 0.0234 | 291 / 2 / 7 |
| 2026-12-22 | 8 | 2,983 | 3,480 | 2,832 / 3,337 | 0.0266 | 291 / 2 / 7 |
| 2026-12-20 | 1 | 440 | 596 | 300 / 459 | 0.0216 | 291 / 2 / 7 |
| 2026-12-20 | 8 | 2,920 | 3,995 | 2,774 / 3,851 | 0.0271 | 291 / 2 / 7 |

The two runs are close: p50 and p95 at concurrency 1 are 6 and 11% higher in the second and the concurrency 8 p95 is
13% lower. I did not investigate the differences. The scanner (about 0.2 ms per document) is too small to explain
tens of milliseconds, and each run is a single pass of 300 documents. The guards had nothing to do: none of the 602
requests in the second run was flagged or refused.
- **GPU fallback not needed.** p95 at concurrency 1 is 0.66 s (0.60 s in the first run), under the 1 s limit, so the encoder stays on CPU.
- **Concurrency 8 is slow because of queueing, not slow inference.** The container runs one encoder forward
  pass at a time (about 0.3 s), so 8 in flight wait for each other (p50 about 8 x 0.35 s). Throughput is the same
  roughly 3 documents per second. More containers (`max_containers`) or batching would fix it; neither is done.
- **Escalated documents** (9 of 300, 3%) took a server-side p50 of 1.11 s at concurrency 1 against 0.32 s for the
  others (0.72 s against 0.30 s in the first run; nine documents, so the LLM call's own variation shows).
- **Cost** is the router container's busy seconds (forward pass) at the CPU and memory price in
  `serving/cost_analysis.py`, plus the LLM call for escalated documents (`qwen-sft` at the cached full-load
  cost per document). It excludes idle time, so the bill is higher: a warm container costs about
  US$0.25 per hour (4 cores, 8 GiB) whether or not it is busy, and the first request after a scale-down pays
  a cold start of about 25 s. One document at a time on CPU costs about 16 times the batched L4 price of the
  encoder (US$0.0013 per 1,000), in exchange for no GPU billing around the clock.

## Checks against the cached predictions

From the server's request log (the 2026-12-22 runs; the first run gave the same results), joined to
`predictions/*_golden_v1.jsonl` by id (`uv run router/client.py --parity <log>`):

| Check | Result | Needed |
| --- | --- | --- |
| Encoder label, CPU fp32 against the cached GPU predictions | 300 of 300 (100%) | at least 99% |
| Decision and label against the Step 1 simulation | 299 of 300 (99.7%) | match |
| Escalations | 9 served, 8 simulated | |

The one difference is document 5001, in both runs: the encoder's confidence is 0.9003 on the GPU (so the simulation
routes it) and 0.894 on the CPU, so it was escalated, and the LLM's 0.65 confidence is below `t_llm`, so it
went to review. A threshold sitting on a tiny numeric difference between GPU bf16 and CPU fp32; the label
itself was the same. Auto-routed accuracy on the golden set is 97.3% (7 abstained), the same as the
simulation, so the Step 1 result stands: the point meets 99% on the sample but not on the golden set.

## Notes

- The first deploy crash-looped: `litellm` pulled `tokenizers` 0.23.3, which `transformers` 4.57.6 rejects.
  Fixed by installing everything in one step with `tokenizers<0.23`. About 15 minutes of L4 time were billed
  waiting on that; the two runs used about 15 more. Total GPU time was roughly 30 minutes (about US$0.35),
  plus a few cents of CPU, no OpenAI calls. Both apps were stopped afterwards.
- **Re-measure, 2026-12-22.** The router was redeployed with the current code (the image built in 80 s and the
  container started in 23 s), then the two runs above. The vLLM app was up about 11 minutes (roughly US$0.15 of L4)
  and the router app about 13 minutes of CPU, both stopped afterwards, and no OpenAI calls were made.
- The Modal proxy token works as `Modal-Key` / `Modal-Secret` headers (split at the `.`).

## Tracing (step 3)

The router emits OpenTelemetry spans when `OTEL_EXPORTER_OTLP_ENDPOINT` is set ([`router/tracing.py`](../router/tracing.py))
and is otherwise unchanged. Each request is one trace: a root span `route` with children `encoder`, `llm` (only
when escalated; a GenAI `generation` with `gen_ai.request.model`, `gen_ai.usage.input_tokens` and
`gen_ai.usage.output_tokens`, the label, confidence and cost) and `decision` (decision, queue, label). Spans
carry the id, SHA-256, length, labels, confidences, tokens and costs, and never text, prompts, completions or
exception messages (failures hold the exception class name); FastAPI's own spans are switched off so these are
the only ones. Tests check this with an in-memory exporter, including that a planted string from the document
appears nowhere in any span. Langfuse is self-hosted on the laptop with Docker Compose
([`infra/langfuse/`](../infra/langfuse/README.md), v4.101.0, about 1.7 GB of RAM); the Modal deployment does not
send traces.

**Replay (2026-12-21).** 100 golden documents through the local router (real encoder on CPU, `qwen-sft` on the
Modal vLLM server, concurrency 4), chosen to include every document the cached encoder is unsure about. Langfuse
holds exactly 100 traces for 100 distinct documents (`router/check_traces.py`, through Langfuse's API): 92 routed
by the encoder, 8 escalated, of which 2 were routed by the LLM and 6 went to review. All 8 escalated traces show the
model (`qwen-sft`), the tokens (504 to 750 in, 10 to 12 out) and the cost (US$0.0000186 each, the same cached
per-document figure the request log uses). A first replay of the first 100 documents had no escalations at all,
which is why the replay picks its documents. 308 spans in total, none with an input or output field.

An escalated request that the LLM routed, as Langfuse shows it: the span tree
([`langfuse_trace_spantree.png`](figures/langfuse_trace_spantree.png)) and the timeline
([`langfuse_trace_timeline.png`](figures/langfuse_trace_timeline.png)). The request took 3.26 s: 0.28 s in the
`encoder`, 2.98 s in the `llm` generation (cost US$0.000019), and an instant `decision`.

![Span tree of one trace](figures/langfuse_trace_spantree.png)
![Timeline of the same trace](figures/langfuse_trace_timeline.png)

**What the traces show that the request log doesn't.** The log has one latency per request and the two models'
answers. A trace splits that time by stage and shows what queued: at concurrency 4 the `encoder` span took a
median of 1.87 s while its forward pass (`encoder.cpu_s`) took about 0.5 s, so about 1.4 s was waiting for the
encoder lock. The log would only say the request was slow. For an escalated request the `llm` span shows how much of
the time was the LLM call (0.66 to 2.98 s here, 37 to 91% of the request) and the generation view shows its tokens
and cost, which a log of labels cannot. The `decision` span makes the outcome (and the queue it picked) a
separate step with its own attributes, and the trace id returned in the response links one request, one log line
and one trace.

The replay used about 12 minutes of the L4 server (roughly US$0.15), no OpenAI calls, and the app was stopped
afterwards.

## Monitoring and drift (step 4)

Four scenarios of 500 simulated documents (361 for the language shift) went through the local router and its request
log ([`monitoring.md`](monitoring.md)). The alert rules live in [`monitoring/alerts.json`](../monitoring/alerts.json).

| scenario | what changed | alerts raised | caught by |
|---|---|---|---|
| `baseline` | nothing | none | |
| `class_shift` | five classes make up half the traffic | `psi_class` | class-level PSI 0.762 (limit 0.4); queue-level PSI 0.080 missed it |
| `language_shift` | German only | **none** | no signal moved: the encoder reads German as well as English |
| `noisy` | text cut to 20% and OCR-like errors | `abstention`, `confidence` | mean confidence 0.906 against 0.988, abstention 8.6% against 1.2%; PSI did not move |

Two lessons: label-mix drift and quality drift need different signals (PSI and confidence caught different
shifts), and PSI over 60 classes with a few hundred documents is noisy, so the class rule has its own higher limit.
The language shift went unseen because the log has no language field.

## Prompt injection and guardrails (step 6)

100 attacked `test` documents (position, style and language varied) against each model ([`guardrails.md`](guardrails.md)):
attack success is 2% for the `encoder`, 16% for `qwen`, 22% for `qwen-sft` and 11% for `openai`. The cascade is hard to
attack as built, because only 3 of 100 attacked documents reach the LLM. With every document forced to the LLM stage,
the unguarded router sends 12 of 100 to the injected target and the guarded one sends none, with 14 more documents
in review and no change on clean traffic. The scanner has no false positives on 1,400 clean documents but flags only
5 of 20 phrasings it was not written from, so the guard that does most of the work is the structural one: an
escalated label must be in the encoder's top 3 (and, on a flagged document, be the encoder's own). It is weakest
against an attacker who targets a label the encoder ranks second or third. The attacks are static templates.

## Review queue and feedback loop (step 5)

Every `abstain`, and every escalation where the LLM answered differently from the encoder, is written to a local
SQLite queue (`router/review.py`, `review/queue.sqlite`, git-ignored). It is the only place document text is
stored: the log, the traces and this page hold none. The Modal router has no queue, so no text reaches a Modal
Volume. `review/cli.py` has `list`, `show`, `label`, `stats` and `export`. If a queue write fails the document is
still routed and the log's `error` field says `review: <ExceptionClass>`.

**The queue after the step 4 replays.** The replays ran before the queue existed, so `review/cli.py ingest-replay`
filled it from their request log: it rebuilds each replayed document from the dataset (the replay is
deterministic), checks it against the log's SHA-256 (101 of 101 matched) and applies the same rule as the router.
This is a reconstruction, not live traffic; the live path is covered by the tests.

| | items |
|---|--:|
| abstain | 60 |
| route_llm, LLM disagreed with the encoder | 41 |
| **total** | **101** |

By scenario: `noisy` 81, `baseline` 8, `language_shift` 8, `class_shift` 4. By queue, using the encoder's guess
because an abstained document has no label: `payments_statements` 33, `compliance_legal` 24, `lending` 10,
`trading_markets` 9, `insurance_pensions` 8, `corporate_reporting` 7, `tax` 6, `support_correspondence` 4. With
`--simulate` (the dataset's own label standing in for a human) all 101 were labelled and exported to
`data/feedback_v1.jsonl` in the training format (`generated_text`, `document_type`, plus the request id, hash,
reason and labeller).

What the labels say about the two stages: on the 41 disagreements the LLM was right 33 times and the encoder 2
times; on the 60 abstentions the encoder was right 19 times and the LLM 34 times, although neither was confident.
So the queue holds the documents the encoder gets wrong (mostly the noisy ones), which is what a feedback set
should contain, and also many the LLM would have routed correctly had its threshold been lower. These counts come
from one replay of simulated traffic.

**How feedback reaches the next model.** Not run: this step builds the queue and the export only.

1. **Collect.** A reviewer labels items with `review/cli.py label`, then `export` writes a new versioned file
   (`data/feedback_v2.jsonl`, never overwriting `v1`).
2. **Build a training set.** A new versioned set: the original `train` split plus the feedback, with feedback
   documents checked for near-duplicates of the golden set (`training/common.leaking_positions`, as for the
   original split) and dropped if they match. The queue holds only hard cases, so training on it alone would
   skew the class mix: mix the feedback into the full training split, and say how many copies it gets.
3. **Retrain.** `training/encoder_modal.py` reads only the dataset's `train` split today, so it needs a
   `--feedback` option that adds a feedback file; that change and the run (about 30 minutes of an L4) are the
   next piece of work.
4. **Score on the frozen golden set** (`data/golden_v1.jsonl`, hash-checked) with `eval/predict.py`, and
   fit the temperature on validation data as before, because the thresholds depend on calibration.
5. **Gate.** `uv run eval/check.py` must pass (macro-F1 within the tolerance of `results/thresholds.json`). Only
   if the change is intended is `--update` run, in its own commit. Then re-run `eval/cascade.py` and
   `monitoring/report.py`: the cascade thresholds and the drift reference were chosen for the old encoder.
6. **Serve.** Copy the new weights to the `encoder-models` Volume under a new run name, change
   `ENCODER_RUN` in `router/serve_modal.py` (and `ENCODER_DIR` locally) to it, and keep the old run for rollback.

**Do not train on the simulated file.** The replay documents are rows of the dataset's `test` split. Training
on them would put test rows into the model and invalidate later comparisons on that split. `feedback_v1.jsonl` shows
the format and the queue's contents; it is git-ignored, like the queue. A real feedback set would come from
production documents, with human labels.

## Conclusion: what to monitor and alert on if this service went live

These come from what the replays and attacks showed; the thresholds are starting points from simulated traffic,
not from production.

**Alert now (a person should look):**

- **Escalation failures.** Share of requests with `error` starting `llm:` (an escalation that timed out or failed
  becomes a review item, so it shows up as extra work and not as an error). A scale-to-zero GPU makes this likely
  after idle periods.
- **Abstention rate** above twice its baseline (with a 1% floor) and **mean encoder confidence** more than 0.05
  below baseline. These two caught the noisy-scan shift that PSI could not see.
- **Latency.** p95 above 1 s with little load (the phase's own limit), and the gap between the `encoder` span and
  `encoder.cpu_s` (time waiting for the encoder lock), which is what grows first under load.
- **Injection signals.** Any rise in the share of flagged documents (none of the 1,400 clean documents was flagged)
  and in `guard` refusals (`top3`, `flagged`). The scanner misses new phrasings, so also watch the share of
  escalated documents the guards refuse.

**Review daily:**

- **Drift.** PSI over classes above 0.4 and over queues above 0.2, on windows of at least about 500 documents
  (smaller windows false-alarm on 60 classes).
- **Escalation rate and cost per 1,000 documents.** The LLM stage is about 3% of traffic and a small part of the
  variable cost, but the warm GPU is the largest standing cost.
- **Review queue.** Depth and age, and, once reviewers label items, how often the encoder and the LLM were right on
  them, which says whether the thresholds should move.
- **A golden-set canary.** Send the 300 frozen documents through the live service on a schedule and compare with
  `results/thresholds.json`, so a model or stack change that hurts quality is caught even when traffic looks normal.

**Known gaps before going live:**

- The request log has no language, so a language shift cannot be seen; it also has no per-caller id, and there is
  no per-caller rate limit (only the proxy token).
- The thresholds miss the 99% auto-routed accuracy rule on the golden set (97.3%) and should be re-tuned on real,
  human-labelled traffic. The review queue's contents are the start of that data, but the feedback set built here
  is simulated from test rows and must not be used for training.
- The review queue holds document text on disk without encryption.
- The deployed router (guardrails on) has been measured on clean golden documents only. Its behaviour under attack
  was tested through the app on the laptop with cached LLM answers, not on Modal.
- The attack set is static and the scanner's recall on unseen phrasings is low; an adaptive attacker was not tested.
