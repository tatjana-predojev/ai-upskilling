# ai-upskilling

Portfolio project for AI application engineer roles: serve, evaluate and fine-tune LLMs on one task,
**financial document routing**. That means classifying a document by type so it reaches the right
back-office queue. Three model families compete on quality, calibration, latency and cost: a
self-hosted LLM (`qwen`), a fine-tuned BERT-like encoder (`encoder`) and an API LLM (`openai`).
Every new experiment, table and figure includes all three. TF-IDF + LightGBM is the classical
reference baseline, not a main competitor. The README is the public
summary of results, so keep it accurate.

## Fixed choices (do not change without asking)

- Dataset: `gretelai/synthetic_pii_finance_multilingual` (Apache 2.0). Splits `train` / `test`.
- Label: `document_type`. Text: `generated_text`. Also used: `language`, `expanded_type`.
- Seed: `0` everywhere.
- LLM comparison sample: `test.shuffle(seed=0).select(range(1000))`. Every model is scored on these
  same 1,000 documents. Prediction `id` = position in this sample.
- Golden set: `data/golden_v1.jsonl`, 300 `test` documents outside the LLM sample (`data/README.md`).
  SHA-256 `9530d1fc45ca2451b2c5ebee9911746aafbad44b3a1f362b5d8190b4e564951b`. Never edit it; a change
  means a new version.
- Self-hosted LLM: `Qwen/Qwen3-4B-Instruct-2507`, vLLM on a Modal L4, served as `qwen`. The Phase 1
  and 2 `qwen` results were measured with `--quantization fp8`; from Phase 3 step 3 the server runs
  BF16 (no quantization) so that the fine-tuned adapters can run on it.
- Fine-tuned encoder: `FacebookAI/xlm-roberta-base` (multilingual), fine-tuned on the `train`
  split on a Modal L4, served as `encoder`. Batch inference on Modal, cost measured in L4 seconds.
- Fine-tuned Qwen (Phase 3): the same Qwen3-4B with a QLoRA adapter, served the same way as `qwen`
  (vLLM, L4, same prompt and schema) as `qwen-sft` and `qwen-grpo`. These are extra rows next
  to the three main models, not replacements.
- API LLM: OpenAI `gpt-4.1-mini`. This is the only paid API, so don't add other providers.
- Output is constrained to the label list with a strict JSON schema `{"label": <enum>}` (see
  `serving/client_classifier.py`).

## Layout

- `serving/serve_vllm.py`: Modal app `doc-router-vllm` (vLLM OpenAI-compatible server, proxy auth on).
- `serving/client_classifier.py`: async client for `qwen` and `openai`. Writes `predictions/*.jsonl`.
  The `encoder` writes predictions in the same format (from `training/`, see `docs/phase2.md` Step 4).
- `serving/cost_analysis.py`: USD per 1,000 docs from prediction files. Prices are constants with a date.
- `baseline/tfidf_lightgbm.ipynb`: exploration plus the TF-IDF + LightGBM and logistic regression baseline.
- `predictions/`: model outputs, git-ignored except the golden-set files `predictions/*_golden_v1.jsonl`
  (CI re-scores them). `models/`: the saved classical models, committed for CI (28 MB; retraining
  with `eval/classical.py` changes them). `results/`: committed summaries, figures and
  `thresholds.json`.
- `eval/inspect_task.py`, `eval/inspect_compare.py`: the golden-set evaluation in Inspect AI (dependency
  group `inspect`, logs in git-ignored `logs/`). The encoder is not part of it.
- `eval/check.py` + `.github/workflows/eval.yml`: regression gate. Macro-F1 may fall `tolerance`
  (0.05) below `results/thresholds.json`; after an intended change run `uv run eval/check.py --update`.
- `training/`: encoder fine-tuning (`encoder_modal.py`, run once, writes `results/encoder_training.json`),
  warm batch-inference app `encoder_serve.py` (`modal deploy`, app `doc-router-encoder`), shared
  `modal_env.py` and pure helpers `common.py`. `training/llm_data.py`: SFT examples, per-class sample
  and split for the Qwen fine-tuning (`uv run --group llm training/llm_data.py --k 100 --stats`).
  `llm_sft_modal.py` (QLoRA SFT) and `llm_grpo_modal.py` (GRPO, own vLLM image) run on Modal; `llm_env.py` is their shared image.
- Phase specs: `docs/phase1.md` (model serving, done), `docs/phase2.md` (evaluation harness, done),
  `docs/phase3.md` (fine-tuning, done), `docs/phase4.md` (routing service, observability, guardrails,
  optional Terraform). New code goes in `eval/`, `training/`, `router/`, `monitoring/`, `infra/`,
  `data/`, `tests/`.

## Commands

```bash
uv sync --group analysis                      # deps incl. notebook/analysis extras
uv run pytest
uv run eval/golden.py                         # rebuild the golden set (same hash expected)
uv run eval/classical.py                      # train TF-IDF + logreg / LightGBM into models/ (~40 min)
uv run eval/predict.py --model lgbm --n 20    # or logreg, qwen, openai; cached in predictions/
uv run eval/report.py                         # results/leaderboard.md and results/figures/
uv run eval/check.py                          # the CI regression gate; --update to re-baseline
uv run --group inspect inspect eval eval/inspect_task.py --model openai/gpt-4.1-mini --log-dir logs
uv run --group inspect eval/inspect_compare.py  # Inspect vs eval/report.py accuracy (see the task docstring for qwen)
uv run modal deploy serving/serve_vllm.py     # start the Qwen server (GPU billed while up)
uv run modal app logs doc-router-vllm         # wait for "Application startup complete"
uv run modal app stop doc-router-vllm         # always stop at the end of a session
uv run serving/client_classifier.py --models qwen openai --n 1000 --concurrency 32
uv run serving/client_classifier.py --summarize predictions/*.jsonl
uv run serving/cost_analysis.py predictions/<qwen>.jsonl predictions/<openai>.jsonl
uv run --group analysis jupyter lab
```

The Modal URL is set in `VLLM_URL` in `serving/client_classifier.py`.

## Secrets (`.env`, never commit)

`HF_TOKEN`, `OPENAI_API_KEY`, `MODAL_PROXY_TOKEN` (format `wk-<id>.ws-<secret>`, sent as
`Authorization: Bearer ...`). Modal also has a secret named `huggingface` with `HF_TOKEN`.

## Rules for the coding agent

- Ask before running anything that costs money or needs the GPU: `modal deploy`/`run`, OpenAI calls
  beyond a `--n 5` smoke test. Never leave a Modal app running. Never create cloud resources
  (`terraform apply` against AWS); Tatjana does that.
- Never put document text in logs, traces or committed files outside `data/`: the dataset is full of
  (synthetic) PII.
- Hugging Face downloads, the Modal endpoint and the OpenAI API are available only on the developer's
  machine.
- Before saying a task is done, run its "done when" checks (`docs/phase<N>.md`) and `uv run pytest` if
  tests exist.
- Python 3.12, uv for dependencies (`uv add`, groups for optional extras), type hints, small pure
  functions, `argparse` CLIs runnable with `uv run`.
- Cache model predictions. Never re-call an API for results that already exist for the same model and
  golden-set version.
- One step per branch and pull request. Commit messages say what changed and why.
