# Serving and client

Document-type classification with two models, constrained to the label list from the dataset
(`gretelai/synthetic_pii_finance_multilingual`, `document_type`):

| name     | model                          | where                                   |
|----------|--------------------------------|-----------------------------------------|
| `qwen`   | `Qwen/Qwen3-4B-Instruct-2507`  | vLLM on Modal (`serve_vllm.py`), L4 GPU |
| `openai` | `gpt-4.1-mini`                 | OpenAI API (nothing to deploy)          |

Run everything from the repo root with `uv run`.

## Setup (`.env`)

```
HF_TOKEN=...             # Hugging Face, for the dataset and model download
OPENAI_API_KEY=...       # OpenAI
MODAL_PROXY_TOKEN=...    # Modal proxy auth token, format wk-<id>.ws-<secret> (no "Bearer " prefix)
```

The Modal server also needs a Modal secret named `huggingface` holding `HF_TOKEN`.

## Deploy the Qwen server

```bash
# persistent deployment (stays up with min_containers=1)
uv run modal deploy serving/serve_vllm.py

# or temporary, hot-reloading, stops when you press Ctrl+C
uv run modal serve serving/serve_vllm.py

uv run modal app logs doc-router-vllm   # watch startup: weights load, compile, "Application startup complete"
uv run modal app stop doc-router-vllm   # take it down (the GPU is billed while a container is up)
```

The server is OpenAI-compatible and is served under the name `qwen`:
`/v1/chat/completions` for requests and `/health` for readiness. Requests need
`Authorization: Bearer <MODAL_PROXY_TOKEN>`.

`modal serve` and `modal deploy` produce different URLs. The `-dev` suffix is the `serve` one.
After a deploy, copy the printed URL into `VLLM_URL` in `client_classifier.py`.

## Run the client

```bash
# defaults: both models, 200 examples, concurrency 8, output in predictions/
uv run serving/client_classifier.py

# quick smoke test
uv run serving/client_classifier.py --n 5 --concurrency 2

# one model
uv run serving/client_classifier.py --models qwen
uv run serving/client_classifier.py --models openai

# load-test style: higher concurrency
uv run serving/client_classifier.py --models qwen --n 200 --concurrency 32
```

| flag            | default        | meaning                                                  |
|-----------------|----------------|----------------------------------------------------------|
| `--models`      | `qwen openai`  | models to run, one after the other                       |
| `--n`           | `200`          | examples (same seeded shuffle for every model)           |
| `--concurrency` | `8`            | requests in flight at once                               |
| `--out`         | `predictions/` | output directory                                         |
| `--summarize`   | -              | print summaries of saved files and exit, nothing is run  |

Before a qwen run the client polls `/health` until the server answers, then sends one untimed
warmup request. The cold start and the warmup are not included in the metrics.

### Summarize saved predictions

```bash
uv run serving/client_classifier.py --summarize predictions/*.jsonl
```

### Output

`predictions/<model>_<YYYYmmdd-HHMMSS>.jsonl`, one JSON object per example (git-ignored):

| field                                | meaning                                              |
|--------------------------------------|------------------------------------------------------|
| `id`                                 | index in the sample                                  |
| `model`                              | `qwen` or `openai`                                   |
| `gold`, `pred`, `correct`            | true label, predicted label, match                   |
| `started_at`, `latency_s`            | request start (epoch seconds) and duration           |
| `prompt_tokens`, `completion_tokens` | token usage                                          |
| `error`                              | exception text if the request failed, else `null`   |

Load for analysis: `pandas.read_json("predictions/qwen_....jsonl", lines=True)`.

## How the output is constrained

Both models get the same `response_format` JSON schema, `{"label": <enum of the labels>}`, with
`strict: true`. OpenAI enforces it natively and vLLM through its structured-output backend, so
`pred` is always one of the labels (unless the request failed, see `error`).

## Cost analysis

```bash
uv run serving/cost_analysis.py predictions/qwen_<stamp>.jsonl predictions/openai_<stamp>.jsonl
```

Prints USD per 1,000 documents for each file:

- **OpenAI:** recorded prompt and completion tokens times the gpt-4.1-mini list price. Cached-input
  discounts are not counted, so this is an upper bound.
- **Qwen:** the run's wall time times the Modal container price (L4 + CPU + memory). That is the cost
  at full load. `--cpu-cores` and `--mem-gib` default to 1 and 0, measured from Modal's usage page on
  2026-12-14 (L4 $0.13, CPU $0.01, no memory line). Cores = (CPU cost / L4 cost) x
  (0.000206 / 0.0000131).
- **Break-even utilization:** how busy the container must be on average before self-hosting stops
  being cheaper than the API. Idle time while the container is up (scaledown window,
  `min_containers=1`) is billed too.

Prices are constants at the top of the script, with their source and the date they were checked.
