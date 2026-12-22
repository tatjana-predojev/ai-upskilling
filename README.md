# ai-upskilling

Serving, evaluating and fine-tuning LLMs on one task, **financial document routing**: classify a
document into one of 60 types so it reaches the right back-office queue. Data:
[`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual)
(synthetic, seven languages, Apache 2.0).

Three model families compete on quality, calibration, latency and cost:

| Name      | Model                                                  | How it runs                            |
|-----------|--------------------------------------------------------|----------------------------------------|
| `qwen`    | `Qwen/Qwen3-4B-Instruct-2507`, zero-shot               | self-hosted, vLLM (FP8) on a Modal L4  |
| `encoder` | `FacebookAI/xlm-roberta-base`, fine-tuned on `train`   | batch inference on a Modal L4          |
| `openai`  | `gpt-4.1-mini`, zero-shot                              | OpenAI API                             |

Phase 3 fine-tunes the same Qwen model and adds two rows next to these (not replacing them):
`qwen-sft` (QLoRA on 6,000 training examples) and `qwen-grpo` (SFT plus a GRPO pass), both served
by the same vLLM server as `qwen`, with the same prompt and output schema.

TF-IDF + LightGBM and logistic regression are classical reference baselines.

## Conclusion

The fine-tuned encoder wins on quality and, among the three main models, on cost: 96.0% accuracy on
the golden set against 83.3% for gpt-4.1-mini and 72.7% for Qwen, at about US$0.001 per 1,000
documents after a US$0.48 training run. Its confidence is also the most useful for routing uncertain
documents to a human (ECE 0.022, 99.3% accuracy on the 90% it is most sure of), while gpt-4.1-mini
(ECE 0.144, 88.1%) and Qwen (ECE 0.235, 75.2%) are overconfident and separate right from wrong much
less well. The catch: TF-IDF + LightGBM matches the encoder on the golden set at a fraction of the
cost, so on this synthetic data a neural model is not needed to reach that quality.

Fine-tuning closes most of the gap for Qwen. SFT on 6,000 examples (US$0.52 of GPU time) lifts the
same Qwen3-4B from 72.7% to 96.0% accuracy on the golden set, level with the encoder (macro-F1 0.954
against 0.955, ECE 0.020 against 0.022). On the 1,000-document sample the encoder is still ahead
(97.9% against 94.6%), and it is about 14 times cheaper (US$0.0013 against US$0.0186 per 1,000 documents)
and 9 times faster per request (p50 299 ms against 2,688 ms). A GRPO pass on top of SFT did not help:
accuracy is the same within noise and calibration is worse (ECE 0.035 against 0.020 on the golden set),
because 86% of the training groups had no reward variance to learn from
([`results/finetune.md`](results/finetune.md)).

## Results

### Golden set (300 documents, about equal numbers per class)

| Model                        | Accuracy | Macro-F1 | ECE   | Accuracy at 90% coverage | USD per 1k docs |
|------------------------------|----------|----------|-------|--------------------------|-----------------|
| Qwen3-4B (zero-shot)         | 72.7%    | 0.715    | 0.235 | 75.2%                    | 0.0138          |
| Qwen3-4B + LoRA (SFT)        | 96.0%    | 0.954    | 0.020 | 98.1%                    | 0.0194          |
| Qwen3-4B + LoRA (SFT + GRPO) | 95.3%    | 0.948    | 0.035 | 97.8%                    | 0.0204          |
| xlm-roberta-base (fine-tuned)| 96.0%    | 0.955    | 0.022 | 99.3%                    | 0.0013          |
| gpt-4.1-mini (zero-shot)     | 83.3%    | 0.807    | 0.144 | 88.1%                    | 0.3435          |
| TF-IDF + LightGBM            | 96.0%    | 0.952    | 0.025 | 99.3%                    | <0.0001 (est.)  |
| TF-IDF + logistic regression | 94.7%    | 0.940    | 0.314 | 97.4%                    | <0.0001 (est.)  |

ECE (expected calibration error) is the gap between a model's confidence and how often it is right;
0 is best. Latency, per-class F1, confused pairs and plots: [`results/leaderboard.md`](results/leaderboard.md).

![Accuracy versus coverage](results/figures/coverage.png)

### 1,000 test documents (throughput and cost)

The same documents for all of them (`test.shuffle(seed=0).select(range(1000))`). The first, encoder and
OpenAI columns were measured on 15 December 2026, the two fine-tuned Qwen columns on 17 and 18 December.

|                        | Qwen3-4B (zero-shot) | Qwen3-4B + SFT | Qwen3-4B + SFT + GRPO | xlm-roberta-base | gpt-4.1-mini |
|------------------------|----------------------|----------------|-----------------------|------------------|--------------|
| Accuracy               | 76.1%                | 94.6%          | 94.3%                 | 97.9%            | 87.8%        |
| Macro-F1               | 0.727                | 0.935          | 0.933                 | 0.972            | 0.835        |
| ECE                    | 0.200                | 0.017          | 0.039                 | 0.006            | 0.102        |
| p50 / p95 latency      | 2,006 / 2,242 ms     | 2,688 / 3,166 ms | 2,908 / 3,333 ms    | 299 / 419 ms     | 640 / 947 ms |
| Throughput             | 15.7 docs/s          | 11.8 docs/s    | 10.9 docs/s           | 199.7 docs/s     | 45.9 docs/s  |
| **Cost per 1,000 docs**| **US$0.0139**        | **US$0.0186**  | **US$0.0200**         | **US$0.0013**    | **US$0.3425** |
| Cost basis             | wall time × L4 + 1 core | same        | same                  | batched L4 seconds + 4 cores | tokens × list price |
| Break-even utilization | 4.1%                 | 5.4%           | 5.8%                  | 0.4%             | -            |

- **Latency is not like for like.** The LLMs had 32 requests in flight; the encoder took one document
  per call. All three include the network round trip from a laptop.
- **`qwen` was measured with FP8 quantization, the fine-tuned rows without it** (BF16 base weights plus a
  LoRA adapter, so that one server can serve all three). Re-running `qwen` on the BF16 server gave p50
  2.52 s instead of 1.87 s on the golden set. The adapters add about 10% latency on top of that.
- **Self-hosted costs assume a busy container.** Break-even utilization is the share of time it must be
  working to beat the API: for Qwen, about 2.5 minutes per hour. Idle time is billed too.
- Prices were checked on 14 December 2026 and are in [`serving/cost_analysis.py`](serving/cost_analysis.py).

### Classical baselines

Trained on all 50,346 training documents ([`eval/classical.py`](eval/classical.py)), LightGBM scores
96.7% accuracy and 0.957 macro-F1 on the full test split, logistic regression 95.9% and 0.948. Even
trained on only 5,000 documents, LightGBM reaches 85.9% on the 1,000-document sample, about 10 points
above zero-shot Qwen and 2 below gpt-4.1-mini
([`baseline/tfidf_lightgbm.ipynb`](baseline/tfidf_lightgbm.ipynb)).

### Fine-tuning Qwen (Phase 3)

- **SFT:** QLoRA (rank 16, all attention and MLP projections) on 6,000 training documents, 100 per
  class, one epoch, loss on the answer only: 29 minutes on an L4, US$0.52. Validation macro-F1 0.944 on
  500 held-out training documents ([`training/llm_sft_modal.py`](training/llm_sft_modal.py),
  [`results/qwen_sft_training.json`](results/qwen_sft_training.json)).
- **GRPO:** 8 samples per prompt, reward 1 / 0 / -1 for a right label / a wrong label / invalid output,
  KL to `qwen-sft`, stopped early at step 200 of 300 when validation fell twice, best step 100. US$0.59
  ([`training/llm_grpo_modal.py`](training/llm_grpo_modal.py),
  [`results/qwen_grpo_training.json`](results/qwen_grpo_training.json)).
- **Serving:** both adapters run on the one vLLM server next to the base model. The served labels match
  training-time decoding on 97.4% (SFT) and 97.6% (GRPO) of 500 documents
  ([`eval/parity.py`](eval/parity.py)).
- **Result:** SFT does the work; GRPO adds nothing measurable when the model is already about 95%
  right. Details and caveats: [`results/finetune.md`](results/finetune.md).

## Routing service (Phase 4)

A document goes to the fine-tuned encoder first (CPU, inside the router). If the encoder is unsure it is escalated to
`qwen-sft`, and if both are unsure it goes to a local human review queue. Summary, architecture diagram and what to
monitor if it went live: [`results/router.md`](results/router.md).

- **Cascade** ([`results/cascade.md`](results/cascade.md), [`router/policy.py`](router/policy.py)): on the golden set
  it routes 8 documents wrongly and sends 6 to review, against 12 wrong for the encoder alone, 50 for `openai` and
  82 for `qwen`. Its auto-routed accuracy there is 97.3%, below the 99% rule it was chosen with on the 1,000-document
  sample, so the thresholds are a starting point.
- **Deployed service** (`doc-router-api` on Modal, encoder on CPU, guardrails on): p95 0.66 s one request at a time,
  about US$0.02 per 1,000 documents (busy time, excluding idle), and 3.5 s p95 with 8 in flight because the encoder runs
  one forward pass at a time. Measured twice (2026-12-20 and, after the redeploy with the final code, 2026-12-22) with
  matching results.
- **Traces** (OpenTelemetry to a laptop Langfuse, [`infra/langfuse/`](infra/langfuse/README.md)), **drift monitoring**
  ([`results/monitoring.md`](results/monitoring.md): confidence and abstention caught the noisy-scan shift, class-level
  PSI the class shift, nothing the language shift), **review queue and feedback loop**
  ([`router/review.py`](router/review.py), [`review/cli.py`](review/cli.py)), and **prompt-injection guardrails**
  ([`results/guardrails.md`](results/guardrails.md): attack success 22% for `qwen-sft` alone, and with every document
  escalated 12 of 100 reach the injected target unguarded against none guarded).
- Not done: the optional Terraform mirror on AWS (step 7). Spec: [`docs/phase4.md`](docs/phase4.md).

## Limitations

- Labels are the dataset's own `document_type`, synthetic and not manually reviewed.
- The golden set has 4 to 7 documents per class, so per-class scores and macro-F1 are coarse.
- `qwen` and gpt-4.1-mini are zero-shot (label names only, no examples or descriptions), while the other
  models learned from the training split: the encoder and the classical models from all of it, the
  fine-tuned Qwen from 6,000 of its 45,311 documents. This compares ways of solving the task, not
  equal-effort models.
- The GRPO result is one run (seed 0, one learning rate, at most 1,200 prompts seen).
- LLM confidence comes from the label tokens' log-probabilities; the two servers may not compute them
  the same way.

## How it is evaluated

- **Frozen golden set:** 300 test documents, checked for near-duplicates of the training data and
  identified by hash ([`data/README.md`](data/README.md)).
- **Encoder training:** 45,311 documents, 5,035 held out for validation, 3 epochs, 31 minutes on one
  L4 ([`training/encoder_modal.py`](training/encoder_modal.py),
  [`results/encoder_training.json`](results/encoder_training.json)). Validation accuracy 98.4%.
- **Regression gate in CI:** every pull request re-scores the models without API keys or a GPU
  ([`.github/workflows/eval.yml`](.github/workflows/eval.yml), [`eval/check.py`](eval/check.py)). It
  fails if a macro-F1 falls more than 0.05 below [`results/thresholds.json`](results/thresholds.json).
- **Cross-check in Inspect AI:** [`eval/inspect_task.py`](eval/inspect_task.py) reproduces both LLMs'
  accuracy within 0.4 points; see [`docs/phase2.md`](docs/phase2.md) for what Inspect adds.

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/). These need no keys or GPU:

```bash
uv sync
uv run pytest
uv run eval/check.py    # the CI regression gate
uv run eval/report.py   # rebuild the golden-set leaderboard and figures from committed predictions
```

Running the models needs a `.env` with `HF_TOKEN`, `OPENAI_API_KEY` and `MODAL_PROXY_TOKEN`, and costs
money. Serving and the LLM client are described in [`serving/README.md`](serving/README.md).

```bash
uv run modal deploy serving/serve_vllm.py        # Qwen server (GPU billed while up)
uv run modal run --detach training/encoder_modal.py::main   # train the encoder
uv run modal deploy training/encoder_serve.py    # encoder inference (one warm L4)
uv run modal run --detach training/llm_sft_modal.py::main    # QLoRA SFT of Qwen (adapter qwen-sft)
uv run modal run --detach training/llm_grpo_modal.py::main   # GRPO on top (adapter qwen-grpo)
uv run eval/predict.py --model encoder --n 20    # or qwen, openai, lgbm, logreg
uv run modal app stop doc-router-vllm            # stop what you deployed
uv run modal app stop doc-router-encoder
```

![Modal dashboard for the doc-router apps](results/figures/modal-dashboard-doc-router-2026-12-14.png)

| Folder      | Contents                                                        |
|-------------|-----------------------------------------------------------------|
| `serving/`  | vLLM app, LLM client, cost analysis                             |
| `training/` | encoder and Qwen (SFT, GRPO) fine-tuning, encoder serving       |
| `eval/`     | golden set, predictors, metrics, leaderboard, CI check, Inspect |
| `data/`     | the frozen golden set                                           |
| `results/`  | committed summaries and figures                                 |
| `baseline/` | exploration notebook                                            |
