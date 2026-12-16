# ai-upskilling

Serving, evaluating and fine-tuning LLMs on a financial document routing task: classify documents
from [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual)
by `document_type`. Setup and scripts are in [`serving/`](serving/README.md).

## Leaderboard (golden set)

[`results/leaderboard.md`](results/leaderboard.md) scores every model on the same 300 documents, with
about equal numbers per class: quality, calibration, latency and cost. It includes the fine-tuned
encoder (`FacebookAI/xlm-roberta-base`, trained on the `train` split by
[`training/encoder_modal.py`](training/encoder_modal.py)): 96.0% accuracy and 0.955 macro-F1 on the
golden set, level with TF-IDF + LightGBM and far above zero-shot Qwen and gpt-4.1-mini.

**Conclusion.** The fine-tuned encoder wins on quality (96.0% accuracy, 0.955 macro-F1 on the golden set,
against 83.3% for gpt-4.1-mini and 72.7% for Qwen), and it also wins on cost (about US$0.001 per 1,000
documents, 10 times below Qwen and 260 times below gpt-4.1-mini, after a US$0.48 training run); its
only equal on the golden set is the TF-IDF + LightGBM reference. Its confidence is the one to trust for
routing to a human: ECE 0.022 and 99.3% accuracy on the 90% most confident documents, while gpt-4.1-mini
is overconfident (ECE 0.144, 88.1% at 90% coverage) and Qwen is badly so (ECE 0.235, 75.2%), so their
confidences cannot separate the documents that need a human from those that don't. All of this is on
synthetic, unreviewed labels (see [`data/README.md`](data/README.md)).

Encoder training: 3 epochs on 45,311 documents (5,035 held out for validation, selection by
macro-F1), 31 minutes on one Modal L4, US$0.48 ([`results/encoder_training.json`](results/encoder_training.json)).
Validation accuracy 98.4%. On the 1,000-document sample it scores 97.9% at about 200 docs/s and
US$0.0013 per 1,000 documents.

## The same evaluation in Inspect AI

[`eval/inspect_task.py`](eval/inspect_task.py) runs the golden set through [Inspect AI](https://inspect.aisi.org.uk/)
with the same prompt, JSON schema and decoding. Its accuracy matches `eval/report.py` within 0.4 points
for both LLMs (Qwen 72.3% against 72.7%, gpt-4.1-mini 83.7% against 83.3%); see
[`docs/phase2.md`](docs/phase2.md) for what Inspect adds. The encoder stays outside Inspect because it
isn't a generative model.

## Regression gate in CI

[`.github/workflows/eval.yml`](.github/workflows/eval.yml) runs on every pull request. It scores the
saved TF-IDF models live on the golden set and re-scores the committed `qwen`, `encoder` and `openai`
golden-set predictions, so it needs no API key and no GPU. [`eval/check.py`](eval/check.py) fails the
check if a model's macro-F1 is more than 0.05 below [`results/thresholds.json`](results/thresholds.json)
(deliberately loose: this is an experiment, and one golden document moves macro-F1 by about 0.5 points).
After an intended change, `uv run eval/check.py --update` records the new baseline.

## Results: the three main models on 1,000 documents (15 December 2026)

Classification of the same 1,000 test documents (`test.shuffle(seed=0).select(range(1000))`), output
constrained to the label list. The LLMs are zero-shot at concurrency 32; the encoder is fine-tuned.
Full table with macro-F1, ECE and latency: [`results/comparison_llm1000.md`](results/comparison_llm1000.md).

|                          | Qwen3-4B on Modal (FP8)                                    | xlm-roberta-base, fine-tuned (Modal L4)                 | gpt-4.1-mini (OpenAI)                                  |
|--------------------------|------------------------------------------------------------|---------------------------------------------------------|--------------------------------------------------------|
| Accuracy                 | 76.1%                                                      | 97.9%                                                   | 87.8%                                                  |
| Macro-F1                 | 0.727                                                      | 0.972                                                   | 0.835                                                  |
| ECE                      | 0.200                                                      | 0.006                                                   | 0.102                                                  |
| Throughput               | 15.7 docs/s (about 56,600 docs/hour)                       | 199.7 docs/s (batches of 32)                            | 45.9 docs/s                                            |
| **Cost per 1,000 docs**  | **US$0.0139**                                              | **US$0.0013**                                           | **US$0.3425**                                          |
| Cost basis               | Wall time × container price (L4 + 1 CPU core, US$0.79/hour) at full load | Batched L4 seconds × container price (L4 + 4 cores) | Tokens × list price (US$0.40 input / US$1.60 output per 1M), no cache discount |
| One-off cost             | -                                                          | US$0.48 training (31 min, L4)                           | -                                                      |
| Break-even utilization   | Cheaper than the API while the container is more than 4.1% busy | Cheaper than the API above 0.4% busy               | -                                                      |

- Fine-tuning closes the accuracy gap and then some: the encoder is 22 points above Qwen and 10 above
  gpt-4.1-mini, and about 10 times cheaper than Qwen per document, for a US$0.48 training run.
- The models tokenize differently, so the same documents give 648 (Qwen) versus 830 (OpenAI) prompt tokens.
- Break-even utilization is the share of time a container must be busy to beat the API. For Qwen, 4.1% is
  about 2.5 minutes of real work per hour the container is up. Idle time is the main cost risk of
  self-hosting, which is why the scaledown window and `min_containers` matter.
- The encoder's p50 latency (about 300 ms) is one document per call from the laptop, network included;
  the LLMs ran with 32 requests in flight.
- Numbers come from [`serving/cost_analysis.py`](serving/cost_analysis.py), with prices checked on 14 December 2026.

## Classical baseline: TF-IDF + LightGBM (14 December 2026)

Same 1,000 test documents as above. Notebook: [`baseline/tfidf_lightgbm.ipynb`](baseline/tfidf_lightgbm.ipynb).

| Model                                      | Accuracy | Macro-F1 | Throughput                        |
|--------------------------------------------|----------|----------|-----------------------------------|
| TF-IDF + LightGBM (trained on 5,000 docs)  | 85.9%    | 0.800    | about 7,600 docs/s, laptop CPU    |
| TF-IDF + logistic regression (full test)   | 81.3%    | 0.745    | -                                 |
| Qwen3-4B zero-shot (vLLM, L4, FP8)         | 76.1%    | 0.727    | 15.7 docs/s                       |
| gpt-4.1-mini zero-shot (OpenAI)            | 87.8%    | 0.835    | 45.9 docs/s                       |
| xlm-roberta-base, fine-tuned on 45,311 docs | 97.9%   | 0.972    | 199.7 docs/s, Modal L4            |

- A classical model trained on a tenth of the data is 10 points above zero-shot Qwen and 1.6 points
  below gpt-4.1-mini, at practically no cost. This was the bar the zero-shot LLMs had to beat.
- Macro-F1 is well below accuracy, so some rare classes are weak. See the per-class table and the
  confused pairs in the notebook.
- On the full test split, LightGBM trained on 5,000 docs scores 85.5% accuracy and 0.808 macro-F1.
- Trained on all 50,346 docs ([`eval/classical.py`](eval/classical.py), LightGBM learning rate 0.05),
  full-test accuracy and macro-F1 are 96.7% and 0.957 for LightGBM, and 95.9% and 0.948 for logistic
  regression.
