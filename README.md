# ai-upskilling

Serving, evaluating and fine-tuning LLMs on a financial document routing task: classify documents
from [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual)
by `document_type`. Setup and scripts are in [`serving/`](serving/README.md).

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
