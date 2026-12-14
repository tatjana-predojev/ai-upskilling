# Phase 2: evaluation harness

Goal: one command scores every classifier on the same frozen golden set and writes a leaderboard of
quality, calibration, latency and cost. The classifiers are TF-IDF + LightGBM, logistic regression,
a fine-tuned encoder, Qwen on Modal and gpt-4.1-mini. CI fails a pull request if quality drops.

Work one step per session: read the step, propose a plan, wait for approval, implement, run the
"done when" checks.

## Step 1: Golden set

`eval/golden.py` samples 300 documents from the **test** split, excluding the 1,000-document LLM
sample. The sample is stratified by `document_type` and `language`, with at least 3 per class. It
writes `data/golden_v1_candidates.csv` (`id`, `language`, `document_type`, `text`, and blank
`reviewed_label` and `note`). A second command runs MinHash (`datasketch`, about 0.8 Jaccard on
5-word shingles) against the training split, drops near-duplicates, freezes the reviewed file to
`data/golden_v1.jsonl` and prints its SHA-256.

Human step: review the CSV and fill `reviewed_label` and `note` where the label is wrong or ambiguous.

Done when: `data/golden_v1.jsonl` is committed, its hash is recorded in `CLAUDE.md`, and
`data/README.md` reports how many labels changed and why.

## Step 2: One predictor interface for every model

`eval/predictors.py` defines `Prediction(label, confidence, latency_s, prompt_tokens,
completion_tokens)` and a `Predictor` protocol with `name` and `predict(texts) -> list[Prediction]`.
It has adapters for TF-IDF + LightGBM and logistic regression (moved from the notebook into
`eval/classical.py`, with artifacts in `models/`), Qwen via the Modal endpoint, and gpt-4.1-mini.
The LLM adapters reuse the prompt and JSON schema from `serving/client_classifier.py`, request
`logprobs`, and use the sum of log-probabilities over the label tokens as confidence. Predictions are
cached in `predictions/<model>_<golden-version>.jsonl`.

Done when: `uv run eval/predict.py --model lgbm --n 20` and the same for `qwen` and `openai` each
produce 20 cached predictions with confidences between 0 and 1.

## Step 3: Metrics and leaderboard

`eval/report.py` reads all cached predictions for a golden-set version and writes
`results/leaderboard.md` with these columns: accuracy, macro-F1, expected calibration error,
accuracy at 90% coverage, p50 and p95 latency, and cost per 1,000 docs (reuse
`serving/cost_analysis.py`). It also writes per-class F1, top confused pairs per model, a
reliability diagram and an accuracy-versus-coverage plot to `results/figures/`.
`tests/test_metrics.py` checks expected calibration error and coverage on tiny hand-made examples.

Done when: `uv run pytest` passes and `uv run eval/report.py` produces the leaderboard for the
Step 2 models.

## Step 4: Fine-tuned encoder baseline

`training/encoder_modal.py` is a Modal function on an L4 that fine-tunes `xlm-roberta-base` on the
training split, excluding golden-set near-duplicates. It uses HF `Trainer`, 2 to 3 epochs, max
length 512, and early stopping on a validation split, and saves to a Modal Volume. A `Predictor`
adapter runs batch inference on Modal.

Done when: the encoder is on the leaderboard and a training run costs under US$3.

## Step 5: The same evaluation in Inspect AI

`eval/inspect_task.py` defines an Inspect `Task` over `data/golden_v1.jsonl`, with the label list in
the system prompt, a generate solver and an exact-match scorer. Run it with
`inspect eval eval/inspect_task.py --model openai/gpt-4.1-mini`, and against the Modal endpoint via
Inspect's OpenAI-compatible provider (check the provider docs for the base URL and key variables).
Use `inspect view` for logs.

Done when: Inspect's accuracy matches `eval/report.py` within 1 point for both LLMs, and a few lines
here describe what Inspect adds (transcripts, retries, log viewer).

## Step 6: Regression gate in CI

`.github/workflows/eval.yml` runs on pull requests. It installs with uv, loads the saved classical
models, scores them on the golden set, and recomputes metrics from the committed cached LLM
predictions. It fails if any macro-F1 drops more than 1 point below `results/thresholds.json`.

Done when: a pull request that deliberately breaks preprocessing turns the check red, and reverting
it turns the check green.

## Deliverable

`results/leaderboard.md`, linked from the README, with a three-sentence conclusion: which model wins
on quality, which on cost, and how far each one's confidence can be trusted to route uncertain
documents to a human.
