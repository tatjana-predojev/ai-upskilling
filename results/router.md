# The routing service (Phase 4)

Written up step by step. This is Step 2: the deployed service and its first measurements.
The architecture diagram, trace screenshot and conclusion come with the later steps.

## Service

`doc-router-api` on Modal ([`router/serve_modal.py`](../router/serve_modal.py)): FastAPI, proxy auth on,
4 physical cores and 8 GiB of memory (CPU only, scales to zero). The fine-tuned encoder runs on CPU in
fp32, one forward pass at a time, loaded from the `encoder-models` Volume. A document the encoder is
unsure about goes to `qwen-sft` on the vLLM app (`doc-router-vllm`) through LiteLLM, with the prompt, schema
and label log-probability confidence of the cached predictions. Thresholds are the Step 1 operating point
(`t_encoder` 0.9, `t_llm` 0.9, [`results/cascade.md`](cascade.md)). Texts over 12,000 characters are truncated.
A failed or timed-out escalation goes to review, never to a queue. The request log holds no document text
(an id, the SHA-256, the length, predictions, decision, latency, cost, and the exception class on error).

## Run on the deployed app (2026-12-20)

300 golden documents, `qwen-sft` server up, after an untimed warmup request. Client-side latency includes
the network.

| Concurrency | p50 (ms) | p95 (ms) | Server-side p50 / p95 (ms) | USD per 1k docs | Route / route_llm / abstain |
| --- | --- | --- | --- | --- | --- |
| 1 | 440 | 596 | 300 / 459 | 0.0216 | 291 / 2 / 7 |
| 8 | 2,920 | 3,995 | 2,774 / 3,851 | 0.0271 | 291 / 2 / 7 |

- **GPU fallback not needed.** p95 at concurrency 1 is 0.60 s, under the 1 s limit, so the encoder stays on CPU.
- **Concurrency 8 is slow because of queueing, not slow inference.** The container runs one encoder forward
  pass at a time (about 0.3 s), so 8 in flight wait for each other (p50 about 8 x 0.35 s). Throughput is the same
  roughly 3 documents per second. More containers (`max_containers`) or batching would fix it; neither is done.
- **Escalated documents** (9 of 300, 3%) took a p50 of 0.72 s at concurrency 1 against 0.30 s for the others.
- **Cost** is the router container's busy seconds (forward pass) at the CPU and memory price in
  `serving/cost_analysis.py`, plus the LLM call for escalated documents (`qwen-sft` at the cached full-load
  cost per document). It excludes idle time, so the bill is higher: a warm container costs about
  US$0.25 per hour (4 cores, 8 GiB) whether or not it is busy, and the first request after a scale-down pays
  a cold start of about 25 s. One document at a time on CPU costs about 16 times the batched L4 price of the
  encoder (US$0.0013 per 1,000), in exchange for no GPU billing around the clock.

## Checks against the cached predictions

From the server's request log of the concurrency 8 run, joined to `predictions/*_golden_v1.jsonl` by id
(`uv run router/client.py --parity <log>`):

| Check | Result | Needed |
| --- | --- | --- |
| Encoder label, CPU fp32 against the cached GPU predictions | 300 of 300 (100%) | at least 99% |
| Decision and label against the Step 1 simulation | 299 of 300 (99.7%) | match |
| Escalations | 9 served, 8 simulated | |

The one difference is document 5001: the encoder's confidence is 0.9003 on the GPU (so the simulation routes
it) and just under 0.9 on the CPU, so it was escalated, and the LLM's 0.65 confidence is below `t_llm`, so it
went to review. A threshold sitting on a tiny numeric difference between GPU bf16 and CPU fp32; the label
itself was the same. Auto-routed accuracy on the golden set is 97.3% (7 abstained), the same as the
simulation, so the Step 1 result stands: the point meets 99% on the sample but not on the golden set.

## Notes

- The first deploy crash-looped: `litellm` pulled `tokenizers` 0.23.3, which `transformers` 4.57.6 rejects.
  Fixed by installing everything in one step with `tokenizers<0.23`. About 15 minutes of L4 time were billed
  waiting on that; the two runs used about 15 more. Total GPU time was roughly 30 minutes (about US$0.35),
  plus a few cents of CPU, no OpenAI calls. Both apps were stopped afterwards.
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
