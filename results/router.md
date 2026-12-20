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

- **CPU fallback not needed.** p95 at concurrency 1 is 0.60 s, under the 1 s limit, so the encoder stays on CPU.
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
