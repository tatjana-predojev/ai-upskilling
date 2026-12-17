# Phase 1: model serving

Status: done (2026-12-13/14). This spec was written afterwards from the plan's Model serving quick
start and the code in `serving/`, so the repo has a spec for every phase. It describes what exists
and the checks it passed. Use it as the reference when you change serving code.

Goal: classify financial documents with a self-hosted LLM and an API LLM, using the same prompt and
constrained output for both, and measure quality, latency, throughput and cost per 1,000 documents.

| Name | Model | Where |
| --- | --- | --- |
| `qwen` | `Qwen/Qwen3-4B-Instruct-2507` | vLLM on a Modal L4 (`serving/serve_vllm.py`) |
| `openai` | `gpt-4.1-mini` | OpenAI API |

## Decisions (ask before changing)

- GPU on Modal (Starter plan credit), an L4. Kaggle and SGLang were considered and dropped.
- vLLM OpenAI-compatible server, model served as `qwen`, `--quantization fp8`. FP8 replaced BF16
  after the first load test: it is faster on the L4 at about the same accuracy.
- The workflow is `modal deploy` plus `modal app stop`, not `modal serve`.
- OpenAI is the only paid API.
- Output is constrained to the label list by a strict JSON schema, `{"label": <enum>}`. The prompt is
  a system message listing the labels plus the document, truncated to 12,000 characters.
- Temperature 0 and `max_tokens=50`.

## Step 1: Modal setup (Tatjana)

Install and authenticate Modal (`uv add modal`, `uv run modal setup`). Create a Modal secret named
`huggingface` with `HF_TOKEN`, and a proxy-auth token for `MODAL_PROXY_TOKEN`. Put `HF_TOKEN`,
`OPENAI_API_KEY` and `MODAL_PROXY_TOKEN` in `.env`, which is never committed.

Done when: `uv run modal profile current` shows the workspace and `.env` holds the three keys.

## Step 2: vLLM server on Modal

`serving/serve_vllm.py` defines the Modal app `doc-router-vllm`:

- Image: `nvidia/cuda:12.9.0-devel-ubuntu22.04` with Python 3.12 and a pinned `vllm` (0.35.0).
- An `@app.server` class on `gpu="L4"`, port 8000, `min_containers=1` for work sessions,
  `scaledown_window=5 min` and `startup_timeout=30 min`.
- Volumes `huggingface-cache` (weights) and `vllm-cache` (compile cache), and the secret `huggingface`.
- Command: `vllm serve <MODEL> --served-model-name qwen --max-model-len 8192
  --gpu-memory-utilization 0.90 --enable-prefix-caching --quantization fp8`.
- Proxy auth stays on (the Modal default). Clients send
  `Authorization: Bearer <MODAL_PROXY_TOKEN>`, in the format `wk-<id>.ws-<secret>`.

Done when: after `uv run modal deploy serving/serve_vllm.py`, `modal app logs doc-router-vllm`
shows "Application startup complete", and `GET /health` with the Bearer header returns 200.
"No upstreams available" means no container is running.

## Step 3: Classification client

`serving/client_classifier.py` is an async client built on LiteLLM:

- `MODELS`: `qwen` maps to `hosted_vllm/qwen` at `VLLM_URL + "/v1"`, with `MODAL_PROXY_TOKEN` as the
  API key. `openai` maps to `openai/gpt-4.1-mini`.
- `messages(doc, labels)` and `response_format(labels)` are the single source of the prompt and
  schema. Later phases import them and must not copy them.
- Sample: the `test` split, `shuffle(seed=0).select(range(n))`, with labels `sorted(set(document_type))`.
- Before a `qwen` run, `wait_until_healthy()` polls `/health`, so the cold start is excluded. One
  untimed warmup request follows.
- Requests run concurrently up to `--concurrency`, behind an `asyncio.Semaphore`.
- Each run writes `predictions/<model>_<YYYYmmdd-HHMMSS>.jsonl` with one record per document:
  `id`, `model`, `gold`, `pred`, `correct`, `started_at`, `latency_s`, `prompt_tokens`,
  `completion_tokens` and `error`.
- `--summarize FILES` prints accuracy, errors, p50 and p95 latency, and requests per second, without
  calling any model.

Done when: `--n 5 --concurrency 2` runs for both models with no errors, and every `pred` is one of
the labels.

## Step 4: Load test

Run `uv run serving/client_classifier.py --models qwen openai --n 1000 --concurrency 32`, then
`--summarize`. Record accuracy, p50 and p95 latency, and requests per second for each model.

Done when: these results are recorded in the plan doc and the README.

| Model | Accuracy | p50 | p95 | Req/s |
| --- | --- | --- | --- | --- |
| Qwen3-4B BF16 | 75.2% | 2.47 s | 3.13 s | 12.85 |
| Qwen3-4B FP8 | 76.2% | 1.88 s | 2.08 s | 16.85 |
| gpt-4.1-mini | 87.5% | 0.64 s | 0.86 s | 47.96 |

## Step 5: Cost per 1,000 documents

`serving/cost_analysis.py FILES` reads prediction files and prints a Markdown table.

- OpenAI cost is the recorded prompt and output tokens times the list price. Cached input is not
  counted, so the figure is an upper bound.
- Qwen cost is the run's wall time times the Modal container price (L4 + CPU cores + memory), which
  is the cost at full load. Default CPU is 1 core and memory 0 GiB, measured from Modal's usage page.
- The break-even utilization is how busy the container must be, on average, before self-hosting
  stops being cheaper than the API.
- Prices are constants at the top of the script, each with its source URL and the date it was
  checked.

Done when: the table is in the README. Results for 1,000 documents: Qwen FP8 cost US$0.013 at full
load (US$0.79 per hour while up), gpt-4.1-mini US$0.34, and the break-even utilization is about 3.8%.

## Operating rules

- `uv run modal app stop doc-router-vllm` at the end of every session. With `min_containers=1`, the
  L4 is billed until you stop the app, about US$18 per day.
- After a deploy, copy the printed URL into `VLLM_URL` if it changed.
- Editing `serve_vllm.py` has no effect on the running app until you deploy again.

## Deliverable

The README results table, with quality, latency, throughput and cost for `qwen` and `openai`. It is
also the starting point that Phase 2 extended to the encoder, the golden set and CI.
