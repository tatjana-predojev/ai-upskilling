# ai-upskilling

Serving, evaluating and fine-tuning LLMs on a financial document routing task: classify documents
from [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual)
by `document_type`. Setup and scripts are in [`serving/`](serving/README.md).

## Leaderboard (golden set)

[`results/leaderboard.md`](results/leaderboard.md) scores every model on the same 300 documents, with
about equal numbers per class: quality, calibration, latency and cost. The fine-tuned encoder is not
on it yet.

## Results: self-hosted vs. API (14 December 2026)

Zero-shot classification of 1,000 documents at concurrency 32, output constrained to the label list.

|                          | Qwen3-4B on Modal (FP8)                                    | gpt-4.1-mini (OpenAI)                                  |
|--------------------------|------------------------------------------------------------|--------------------------------------------------------|
| Accuracy                 | 76.2%                                                      | 87.5%                                                  |
| Prompt tokens per doc    | 648                                                        | 830                                                    |
| Output tokens per doc    | 12.0                                                       | 6.6                                                    |
| Throughput               | 16.85 docs/s (about 60,700 docs/hour)                      | 47.96 docs/s                                           |
| **Cost per 1,000 docs**  | **US$0.013**                                               | **US$0.343**                                           |
| Cost basis               | Wall time × container price (L4 + 1 CPU core, US$0.79/hour) at full load | Tokens × list price (US$0.40 input / US$1.60 output per 1M), no cache discount |
| Break-even utilization   | Cheaper than the API while the container is more than 3.8% busy | -                                                 |

- At full load, self-hosting is about 26 times cheaper but 11 points less accurate. Closing the
  accuracy gap is the goal of the fine-tuning phase.
- The models tokenize differently, so the same documents give 648 versus 830 prompt tokens.
- 3.8% utilization is about 2.3 minutes of real work per hour the container is up. Idle time is
  the main cost risk of self-hosting, which is why the scaledown window and `min_containers` matter.
- Numbers come from [`serving/cost_analysis.py`](serving/cost_analysis.py), with prices checked on 14 December 2026.

## Classical baseline: TF-IDF + LightGBM (14 December 2026)

Same 1,000 test documents as above. Notebook: [`baseline/tfidf_lightgbm.ipynb`](baseline/tfidf_lightgbm.ipynb).

| Model                                      | Accuracy | Macro-F1 | Throughput                        |
|--------------------------------------------|----------|----------|-----------------------------------|
| TF-IDF + LightGBM (trained on 5,000 docs)  | 85.9%    | 0.800    | about 7,600 docs/s, laptop CPU    |
| TF-IDF + logistic regression (full test)   | 81.3%    | 0.745    | -                                 |
| Qwen3-4B zero-shot (vLLM, L4, FP8)         | 76.2%    | -        | 16.85 docs/s                      |
| gpt-4.1-mini zero-shot (OpenAI)            | 87.5%    | -        | 47.96 docs/s                      |

- A classical model trained on a tenth of the data is 10 points above zero-shot Qwen and 1.6 points
  below gpt-4.1-mini, at practically no cost. This is the bar the LLMs have to beat.
- Macro-F1 is well below accuracy, so some rare classes are weak. See the per-class table and the
  confused pairs in the notebook.
- On the full test split, LightGBM trained on 5,000 docs scores 85.5% accuracy and 0.808 macro-F1.
- Trained on all 50,346 docs ([`eval/classical.py`](eval/classical.py), LightGBM learning rate 0.05),
  full-test accuracy and macro-F1 are 96.7% and 0.957 for LightGBM, and 95.9% and 0.948 for logistic
  regression.
