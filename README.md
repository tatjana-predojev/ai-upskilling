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

TF-IDF + LightGBM and logistic regression are classical reference baselines.

## Conclusion

The fine-tuned encoder wins on quality and, among the three main models, on cost: 96.0% accuracy on
the golden set against 83.3% for gpt-4.1-mini and 72.7% for Qwen, at about US$0.001 per 1,000
documents after a US$0.48 training run. Its confidence is also the most useful for routing uncertain
documents to a human (ECE 0.022, 99.3% accuracy on the 90% it is most sure of), while gpt-4.1-mini
(ECE 0.144, 88.1%) and Qwen (ECE 0.235, 75.2%) are overconfident and separate right from wrong much
less well. The catch: TF-IDF + LightGBM matches the encoder on the golden set at a fraction of the
cost, so on this synthetic data a neural model is not needed to reach that quality.

## Results

### Golden set (300 documents, about equal numbers per class)

| Model                        | Accuracy | Macro-F1 | ECE   | Accuracy at 90% coverage | USD per 1k docs |
|------------------------------|----------|----------|-------|--------------------------|-----------------|
| Qwen3-4B (zero-shot)         | 72.7%    | 0.715    | 0.235 | 75.2%                    | 0.0138          |
| xlm-roberta-base (fine-tuned)| 96.0%    | 0.955    | 0.022 | 99.3%                    | 0.0013          |
| gpt-4.1-mini (zero-shot)     | 83.3%    | 0.807    | 0.144 | 88.1%                    | 0.3435          |
| TF-IDF + LightGBM            | 96.0%    | 0.952    | 0.025 | 99.3%                    | <0.0001 (est.)  |
| TF-IDF + logistic regression | 94.7%    | 0.940    | 0.314 | 97.4%                    | <0.0001 (est.)  |

ECE (expected calibration error) is the gap between a model's confidence and how often it is right;
0 is best. Latency, per-class F1, confused pairs and plots: [`results/leaderboard.md`](results/leaderboard.md).

![Accuracy versus coverage](results/figures/coverage.png)

### 1,000 test documents (throughput and cost)

The same documents for all three (`test.shuffle(seed=0).select(range(1000))`), 15 December 2026.

|                        | Qwen3-4B on Modal        | xlm-roberta-base on Modal | gpt-4.1-mini            |
|------------------------|--------------------------|---------------------------|-------------------------|
| Accuracy               | 76.1%                    | 97.9%                     | 87.8%                   |
| Macro-F1               | 0.727                    | 0.972                     | 0.835                   |
| ECE                    | 0.200                    | 0.006                     | 0.102                   |
| p50 / p95 latency      | 2,006 / 2,242 ms         | 299 / 419 ms              | 640 / 947 ms            |
| Throughput             | 15.7 docs/s              | 199.7 docs/s              | 45.9 docs/s             |
| **Cost per 1,000 docs**| **US$0.0139**            | **US$0.0013**             | **US$0.3425**           |
| Cost basis             | wall time × L4 + 1 core  | batched L4 seconds + 4 cores | tokens × list price  |
| Break-even utilization | 4.1%                     | 0.4%                      | -                       |

- **Latency is not like for like.** The LLMs had 32 requests in flight; the encoder took one document
  per call. All three include the network round trip from a laptop.
- **Self-hosted costs assume a busy container.** Break-even utilization is the share of time it must be
  working to beat the API: for Qwen, about 2.5 minutes per hour. Idle time is billed too.
- Prices were checked on 14 December 2026 and are in [`serving/cost_analysis.py`](serving/cost_analysis.py).

### Classical baselines

Trained on all 50,346 training documents ([`eval/classical.py`](eval/classical.py)), LightGBM scores
96.7% accuracy and 0.957 macro-F1 on the full test split, logistic regression 95.9% and 0.948. Even
trained on only 5,000 documents, LightGBM reaches 85.9% on the 1,000-document sample, about 10 points
above zero-shot Qwen and 2 below gpt-4.1-mini
([`baseline/tfidf_lightgbm.ipynb`](baseline/tfidf_lightgbm.ipynb)).

## Limitations

- Labels are the dataset's own `document_type`, synthetic and not manually reviewed.
- The golden set has 4 to 7 documents per class, so per-class scores and macro-F1 are coarse.
- The LLMs are zero-shot (label names only, no examples or descriptions), while the other models learned
  from the training split. This compares ways of solving the task, not equal-effort models.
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
uv run eval/predict.py --model encoder --n 20    # or qwen, openai, lgbm, logreg
uv run modal app stop doc-router-vllm            # stop what you deployed
uv run modal app stop doc-router-encoder
```

![Modal dashboard for the doc-router apps](results/figures/modal-dashboard-doc-router-2026-12-14.png)

| Folder      | Contents                                                        |
|-------------|-----------------------------------------------------------------|
| `serving/`  | vLLM app, LLM client, cost analysis                             |
| `training/` | encoder fine-tuning and serving                                 |
| `eval/`     | golden set, predictors, metrics, leaderboard, CI check, Inspect |
| `data/`     | the frozen golden set                                           |
| `results/`  | committed summaries and figures                                 |
| `baseline/` | exploration notebook                                            |
