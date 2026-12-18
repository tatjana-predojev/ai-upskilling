# Phase 3: fine-tune Qwen and compare it with the encoder

Goal: find out whether fine-tuning closes the gap between the self-hosted LLM and the encoder. On the
1,000-document sample, zero-shot Qwen3-4B has macro-F1 0.727 and the fine-tuned xlm-roberta-base
encoder has 0.972. We fine-tune the **same** `Qwen/Qwen3-4B-Instruct-2507` with QLoRA (SFT), then try
GRPO on top. Each variant is served the same way as `qwen` (vLLM, L4, same prompt and JSON
schema) and scored with the Phase 2 harness. That way, the only thing that changes is the weights.

New model names (rows next to the three main models, which stay in every table):

- `qwen-sft`: Qwen3-4B + LoRA adapter from supervised fine-tuning.
- `qwen-grpo`: `qwen-sft` + a GRPO pass with a verifiable reward.

Budget: under US$10 of Modal credit for the whole phase. Every Modal job logs its GPU seconds and USD
to its `results/*_training.json`, like `results/encoder_training.json`.

Work one step per session: read the step, propose a plan, wait for approval, implement, then run the
"done when" checks. Ask before any `modal run` or `modal deploy`.

## Decisions for this phase (ask before changing)

- Library: Unsloth (QLoRA, 4-bit base) on top of TRL's `SFTTrainer` and `GRPOTrainer`. Pin
  versions in the Modal image. Check Unsloth's docs for the current Qwen3-4B notebooks and the
  versions they pin, because these libraries move fast.
- LoRA: rank 16, alpha 32, dropout 0, on all attention and MLP projections. Seed 0.
- Output: the label only, as `{"label": "<type>"}`. There is no reasoning text, so the served model
  stays comparable with `qwen` and generates only about 10 tokens.
- Prompt: exactly `serving.client_classifier.messages(doc, labels)`, with the same 60 labels in the
  same order. The model must not learn a prompt that the harness doesn't send.
- Loss: on the assistant answer only (completion-only loss); the prompt tokens are masked.
- Data: the `train` split, using the same train / validation split as the encoder
  (`training.common.split_train_val`). Leave out documents that `training.common.leaking_positions`
  flags against the golden set and the LLM sample. Test documents are never used for training or
  model selection.
- Serving: the same vLLM version and flags as `serving/serve_vllm.py`, without `--quantization fp8`
  (decided in step 3: the server runs BF16 so the adapters run on plain base weights).

## Step 1: SFT data and chat format (laptop only)

`training/llm_data.py` holds pure functions, tested in `tests/test_llm_data.py`:

- `per_class_sample(labels, k, seed=0)`: positions of at most `k` documents per class from the
  training positions, stratified and deterministic.
- `sft_example(doc, label, labels)`: `{"messages": messages(doc, labels) + [{"role": "assistant",
  "content": answer(label)}]}`.
- `answer(label)`: the exact JSON string that the base model produces under the schema. Look at the
  raw `content` of 5 cached or freshly generated `qwen` answers. Copy their spacing (for example,
  `{"label": "X"}` versus `{"label":"X"}`), and pin it in a test.

Also add a CLI, `uv run training/llm_data.py --k 100 --stats`. It prints the class counts and the
token-length percentiles of full examples, using the Qwen tokenizer (from Hugging Face, so it runs on
the laptop). It also checks that the chat template puts the assistant answer last and that the
prompt part matches what vLLM renders for the same messages.

Done when: `uv run pytest` passes and the stats are printed for `--k 100`, which is about 6,000
examples. Record the p95 example length; it sets `max_seq_length` in Step 2.

## Step 2: QLoRA SFT on Modal

`training/llm_sft_modal.py` (app `doc-router-qwen-train`, L4) follows the shape of
`training/encoder_modal.py`. It has `--smoke` (300 examples, 30 steps), resume from the last
checkpoint, a golden-hash check, and a `fetch` entry point that rewrites
`results/qwen_sft_training.json`.

- Train on `per_class_sample(k=100)`, which is about 6,000 examples, for 1 epoch. Use learning rate
  2e-4 with cosine decay and 3% warmup, an effective batch of 16, bf16, gradient checkpointing, and
  `max_seq_length` from Step 1 (measured: p95 = 750 tokens, max 788, so use 800 and nothing is cut).
  The chat template ends an example with `<|im_end|>\n`; the completion-only mask must cover the
  answer, `<|im_end|>` and that `\n`.
- Evaluate on 500 validation documents by greedy decoding of the label: report accuracy, macro-F1
  and the share of invalid JSON. This is the model-selection number, not the golden set.
- Save the adapter to a new Volume, `qwen-models`, under `<run>/adapter`. Also save the merged BF16
  model under `<run>/merged`, as a fallback for Step 3.
- The JSON file holds the hyperparameters, data counts, loss curve, validation metrics, train
  seconds, GPU type and USD. Reuse `serving/cost_analysis.py` prices.

Done when: the smoke run passes, the full run finishes under US$3, the validation macro-F1 is in
the JSON, and `results/qwen_sft_training.json` is committed.

## Step 3: Serve and score `qwen-sft`

Extend `serving/serve_vllm.py` so the same app can also serve the fine-tuned model:

1. First choice: add `--enable-lora --max-lora-rank 16 --lora-modules qwen-sft=<adapter path>` to the
   server (BF16, no FP8). One GPU then serves `qwen` and `qwen-sft`, and later `qwen-grpo`.
2. Fallback: serve `<run>/merged` as `--served-model-name qwen-sft`, as a second `@app.server` class
   or a parameter.

Parity check: on 500 validation documents (`uv run eval/parity.py`), the vLLM labels agree with the
training-time greedy labels on at least 97% of documents. If they don't, find out why (for example the
chat template, LoRA, or truncation) before scoring. The first version of this check used 50 documents
and 98%; one document is 2 points there, and the first 50 gave 96.0%. The 500 gave 97.4%, with the
differences between neighbouring classes (Credit / Loan Application, Payment / Trade Confirmation).

Then add `qwen-sft` to `MODELS` in `serving/client_classifier.py` and to `LLMS` in
`eval/predict.py`. Score it on the golden set and on the 1,000-document sample. Add it to
`eval/report.py` (leaderboard, comparison table and figures), to `CACHED` in `eval/check.py`, and
to `results/thresholds.json` (`uv run eval/check.py --update`). Commit
`predictions/qwen-sft_golden_v1.jsonl`.

Done when: `qwen-sft` is in `results/leaderboard.md` and `results/comparison_llm1000.md` with every
column. Cost uses the same full-load method as `qwen`. CI is green.

## Step 4: GRPO on top of SFT

`training/llm_grpo_modal.py` starts from the `qwen-sft` adapter and runs TRL `GRPOTrainer` through
Unsloth, with vLLM generation on the same L4.

- Prompts: 2,000 training documents not used in Step 2. Oversample the classes the SFT model
  confuses most on validation (the top confused pairs), at most 50% of the prompts.
- Reward (pure function in `training/llm_data.py`, unit-tested): 1.0 for the correct label, 0.0 for
  a valid but wrong label, and -1.0 for invalid JSON or a label outside the list.
- Settings: 8 generations per prompt at temperature 1.0, a KL coefficient of 0.04 (the TRL default
  unless Unsloth's notebook suggests otherwise), up to 300 steps, and a validation check every 50
  steps. Stop early if validation macro-F1 drops two checks in a row.
- Log the mean reward, the reward standard deviation within groups (near 0 means nothing to learn),
  the KL and the validation macro-F1 to `results/qwen_grpo_training.json`.

Decisions made when building the app (`training/llm_grpo_modal.py`, app `doc-router-qwen-grpo`):

- Reference model. A PEFT model uses "adapter off" as the KL reference, so continuing to train the SFT
  adapter would anchor GRPO to zero-shot Qwen. The app loads `qwen-sft/merged` (BF16) and trains a new
  rank-16 LoRA on it; the reference is then `qwen-sft`. The merged model must reproduce the SFT
  validation macro-F1 at step 0 (within 0.03) or the run stops.
- Serving. The new LoRA is stacked onto the SFT adapter (`stack_lora`, exact: W + B1 A1 + B2 A2) into
  one rank-32 adapter at `qwen-grpo/adapter`. Step 3's method then works, with `MAX_LORA_RANK = 32`.
- Image. vLLM 0.15.1 (Unsloth's Qwen3 GRPO notebook) needs torch 2.9.1, so GRPO has its own image
  (`grpo_image`); the SFT image keeps torch 2.14.1. Generation is vLLM inside the training process.
- Batch: 8 generations per prompt, 4 prompts per step, so 300 steps see 1,200 of the 2,000 prompts.
  Learning rate 2e-5 (not in the spec). The model must write valid JSON without the schema during
  training, the same as in the SFT validation; the schema is applied only when serving.
- The adapter with the best validation macro-F1 is kept (step 0 included, so GRPO can't end below
  `qwen-sft` on validation).

Serve it as `qwen-grpo` (Step 3's method) and score it like `qwen-sft`.

Done when: `qwen-grpo` is on both tables, a training run costs under US$3, and `results/finetune.md`
answers one question in a paragraph with numbers: did GRPO help when the label is already
verifiable and SFT is already strong? Cover the accuracy, the calibration (ECE) and the share of
groups with zero reward variance.

## Step 5: How much data does each model need?

This is the research question. As labelled data shrinks, when does a fine-tuned LLM beat a
fine-tuned encoder?

- Train SFT adapters at k = 10, 30 and 100 examples per class; k = 100 is Step 2's run. Train the
  encoder at k = 10, 30, 100 and the full set; full is the Phase 2 run. Use the same per-class
  sample for both models at each k.
- Encoder: add a `--k` option to `training/encoder_modal.py`. Keep the hyperparameters, but scale the
  epochs so small runs take at least 300 steps.
- Score every model on the golden set only, to keep it cheap. With multi-LoRA (Step 3, option 1),
  all adapters run on one server.
- `results/figures/data_efficiency.png` plots golden macro-F1 against examples per class (log x),
  with one line per model family. Add horizontal lines for zero-shot `qwen` and `openai`, plus
  TF-IDF + LightGBM trained at the same k as a reference.

Done when: the figure and a table with training USD per point are in `results/finetune.md`, and the
whole step costs under US$4.

## Step 6: Forgetting check and model card

- Forgetting: run a small general benchmark on `qwen` and `qwen-sft` through Inspect, using the
  OpenAI-compatible provider from Phase 2 Step 5. Use IFEval from `inspect_evals` with `--limit 200`,
  or another small benchmark if IFEval needs a judge. Report both scores in `results/finetune.md`.
  The question is whether the adapter hurt general instruction following, and whether that matters
  for a routing model.
- Model card: `training/MODEL_CARD.md` for the `qwen-sft` adapter. It covers the base model, data
  and licence (Apache 2.0 dataset), the training recipe, the golden and 1,000-document results next
  to the three main models, the limitations (synthetic, unreviewed labels; 60 fixed classes; prompt
  must list the labels) and the cost. Pushing it to the Hugging Face Hub is Tatjana's step, so prepare
  the command but don't run it.

Done when: both benchmark scores are in `results/finetune.md` and `training/MODEL_CARD.md` is
committed.

## Deliverable

`results/finetune.md`, linked from the README. It has the final table (`qwen`, `qwen-sft`,
`qwen-grpo`, `encoder`, `openai`, with TF-IDF + LightGBM for reference) on quality, ECE, p95
latency, throughput and cost per 1,000 docs, plus the training cost per model. It also has the
data-efficiency figure and a short conclusion: whether to fine-tune an LLM or an encoder for this
task, at what data size, and what GRPO added.
