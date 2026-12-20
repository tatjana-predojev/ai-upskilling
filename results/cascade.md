# Cascade policy (Phase 4, step 1)

Simulated offline on cached predictions: no model calls. Thresholds are chosen on the 1,000-document LLM sample and then scored unchanged on the golden set (300 documents).

Policy: the encoder's temperature-scaled confidence at or above `t_encoder` routes the document. Otherwise the escalation LLM is asked; its label is accepted if its confidence is at least `t_llm` or (with `trust_agreement`) if it equals the encoder's label. Otherwise the document is abstained to human review. Selection rule: cheapest point with at least 99% accuracy on auto-routed documents and at most 5% abstention.

## Chosen operating point

**Escalation model `qwen-sft`, `t_encoder` = 0.9, `t_llm` = 0.9, trust_agreement = False.**

| Set | Auto-routed accuracy | Auto-routed share | Escalation | Abstention | USD per 1k | p95 latency (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Sample (1,000, chosen on) | 99.1% | 97.8% | 2.9% | 2.2% | 0.0018 | 0.47 |
| Golden (300, check) | 97.3% | 98.0% | 2.7% | 2.0% | 0.0018 | 0.44 |

**The golden-set check fails the rule:** auto-routed accuracy is 97.3% (need 99%). The sample's 99% rests on a handful of errors in about 1,000 documents, and the golden set has equal class weights, so it is harder (the encoder alone scores 96.0% there against 97.9% on the sample). Treat the thresholds as a starting point and re-tune them on the deployed service in step 2.

## Both escalation models at their best point (sample / golden)

| Escalation model | Meets rule | t_encoder | t_llm | trust_agreement | Auto acc. | Escalation | Abstention | USD per 1k (sample) | p95 s (sample) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen-sft | yes | 0.99 | 0.99 | True | 99.1% / 98.3% | 16.1% / 20.0% | 2.6% / 3.3% | 0.0043 | 3.06 |
| qwen-sft | yes | 0.9 | 0.9 | False | 99.1% / 97.3% | 2.9% / 2.7% | 2.2% / 2.0% | 0.0018 | 0.47 |
| openai | no | 0.9 | 0.999 | True | 98.4% / 96.6% | 2.9% / 2.7% | 0.6% / 0.7% | 0.0112 | 0.47 |
| openai | no | 0.9 | 0.999 | False | 98.5% / 97.0% | 2.9% / 2.7% | 1.0% / 1.0% | 0.0112 | 0.47 |

## A stricter alternative

The cheapest point that meets the rule on the sample **and** on the golden set. It uses the golden set to choose, so its golden numbers are no longer an independent check.

| Escalation model | t_encoder | t_llm | trust_agreement | Auto acc. (sample / golden) | Escalation | Abstention | USD per 1k | p95 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen-sft | no point meets the rule on both sets | | | | | | | |
| openai | no point meets the rule on both sets | | | | | | | |

## Compared with each model alone (every document, no abstention)

| Model | Sample accuracy | Golden accuracy | USD per 1k (sample) | p95 latency (s, sample) |
| --- | --- | --- | --- | --- |
| encoder | 97.9% | 96.0% | 0.0013 | 0.42 |
| qwen-sft | 94.6% | 96.0% | 0.0186 | 3.17 |
| openai | 87.8% | 83.3% | 0.3425 | 0.95 |

## Do the encoder's and the LLM's errors overlap?

Each model's own prediction on every document, no thresholds.

| Escalation model | Set | Encoder errors | LLM errors | Both wrong | Both wrong, same label | LLM right, encoder wrong | LLM wrong, encoder right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen-sft | sample | 21 | 54 | 10 | 7 | 11 | 44 |
| qwen-sft | golden | 12 | 12 | 5 | 4 | 7 | 7 |
| openai | sample | 21 | 122 | 9 | 4 | 12 | 113 |
| openai | golden | 12 | 50 | 9 | 7 | 3 | 41 |

![accuracy against abstention](figures/cascade.png)

## Notes

- Cost is per document from the cached runs: the encoder at its batched L4 seconds (the CPU price in the router is measured in step 2), `openai` at tokens times list price, `qwen-sft` at the wall time of its sample run times the Modal L4 price (full load; an idle server costs more per document, `openai` has no idle cost). The LLM cost is applied to escalated documents only and the same per-document costs are used on the golden set.
- Latency: per document, the encoder's latency plus the LLM's for escalated documents, from the cached runs. The encoder's was measured one document at a time from the laptop and the LLMs' with 32 requests in flight, so these are rough estimates; step 2 measures the deployed service.
- Thresholds are tuned on the sample, so its numbers are optimistic; the golden row is the check.

## Full grid (trust_agreement = true, sample)

<details><summary>qwen-sft</summary>

| t_encoder | t_llm | Auto-routed accuracy | Escalation | Abstention | USD per 1k | p95 latency (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 97.9% | 0.1% | 0.0% | 0.0013 | 0.42 |
| 0.5 | 0.5 | 97.9% | 0.1% | 0.0% | 0.0013 | 0.42 |
| 0.5 | 0.8 | 97.9% | 0.1% | 0.0% | 0.0013 | 0.42 |
| 0.5 | 0.9 | 97.9% | 0.1% | 0.0% | 0.0013 | 0.42 |
| 0.5 | 0.99 | 97.9% | 0.1% | 0.0% | 0.0013 | 0.42 |
| 0.5 | 0.999 | 97.9% | 0.1% | 0.0% | 0.0013 | 0.42 |
| 0.7 | 0 | 98.1% | 1.3% | 0.0% | 0.0015 | 0.43 |
| 0.7 | 0.5 | 98.2% | 1.3% | 0.1% | 0.0015 | 0.43 |
| 0.7 | 0.8 | 98.4% | 1.3% | 0.5% | 0.0015 | 0.43 |
| 0.7 | 0.9 | 98.4% | 1.3% | 0.5% | 0.0015 | 0.43 |
| 0.7 | 0.99 | 98.4% | 1.3% | 0.6% | 0.0015 | 0.43 |
| 0.7 | 0.999 | 98.4% | 1.3% | 0.7% | 0.0015 | 0.43 |
| 0.8 | 0 | 98.1% | 1.9% | 0.0% | 0.0016 | 0.44 |
| 0.8 | 0.5 | 98.3% | 1.9% | 0.2% | 0.0016 | 0.44 |
| 0.8 | 0.8 | 98.6% | 1.9% | 0.8% | 0.0016 | 0.44 |
| 0.8 | 0.9 | 98.6% | 1.9% | 0.8% | 0.0016 | 0.44 |
| 0.8 | 0.99 | 98.6% | 1.9% | 0.9% | 0.0016 | 0.44 |
| 0.8 | 0.999 | 98.6% | 1.9% | 1.0% | 0.0016 | 0.44 |
| 0.9 | 0 | 98.1% | 2.9% | 0.0% | 0.0018 | 0.47 |
| 0.9 | 0.5 | 98.3% | 2.9% | 0.2% | 0.0018 | 0.47 |
| 0.9 | 0.8 | 98.7% | 2.9% | 1.0% | 0.0018 | 0.47 |
| 0.9 | 0.9 | 98.7% | 2.9% | 1.0% | 0.0018 | 0.47 |
| 0.9 | 0.99 | 98.7% | 2.9% | 1.1% | 0.0018 | 0.47 |
| 0.9 | 0.999 | 98.7% | 2.9% | 1.2% | 0.0018 | 0.47 |
| 0.95 | 0 | 97.9% | 3.9% | 0.0% | 0.0020 | 0.50 |
| 0.95 | 0.5 | 98.1% | 3.9% | 0.2% | 0.0020 | 0.50 |
| 0.95 | 0.8 | 98.8% | 3.9% | 1.3% | 0.0020 | 0.50 |
| 0.95 | 0.9 | 98.8% | 3.9% | 1.3% | 0.0020 | 0.50 |
| 0.95 | 0.99 | 98.8% | 3.9% | 1.4% | 0.0020 | 0.50 |
| 0.95 | 0.999 | 98.8% | 3.9% | 1.6% | 0.0020 | 0.50 |
| 0.98 | 0 | 97.7% | 6.8% | 0.0% | 0.0026 | 2.82 |
| 0.98 | 0.5 | 97.9% | 6.8% | 0.2% | 0.0026 | 2.82 |
| 0.98 | 0.8 | 98.8% | 6.8% | 1.5% | 0.0026 | 2.82 |
| 0.98 | 0.9 | 98.8% | 6.8% | 1.5% | 0.0026 | 2.82 |
| 0.98 | 0.99 | 98.8% | 6.8% | 1.6% | 0.0026 | 2.82 |
| 0.98 | 0.999 | 98.8% | 6.8% | 1.8% | 0.0026 | 2.82 |
| 0.99 | 0 | 97.3% | 16.1% | 0.0% | 0.0043 | 3.06 |
| 0.99 | 0.5 | 97.7% | 16.1% | 0.4% | 0.0043 | 3.06 |
| 0.99 | 0.8 | 98.8% | 16.1% | 2.0% | 0.0043 | 3.06 |
| 0.99 | 0.9 | 98.8% | 16.1% | 2.1% | 0.0043 | 3.06 |
| 0.99 | 0.99 | 99.1% | 16.1% | 2.6% | 0.0043 | 3.06 |
| 0.99 | 0.999 | 99.2% | 16.1% | 2.9% | 0.0043 | 3.06 |
| 0.995 | 0 | 96.6% | 35.5% | 0.0% | 0.0079 | 3.27 |
| 0.995 | 0.5 | 97.1% | 35.5% | 0.5% | 0.0079 | 3.27 |
| 0.995 | 0.8 | 98.6% | 35.5% | 2.5% | 0.0079 | 3.27 |
| 0.995 | 0.9 | 98.6% | 35.5% | 2.6% | 0.0079 | 3.27 |
| 0.995 | 0.99 | 99.1% | 35.5% | 3.3% | 0.0079 | 3.27 |
| 0.995 | 0.999 | 99.2% | 35.5% | 3.6% | 0.0079 | 3.27 |
| 0.999 | 0 | 94.6% | 100.0% | 0.0% | 0.0199 | 3.50 |
| 0.999 | 0.5 | 95.2% | 100.0% | 0.6% | 0.0199 | 3.50 |
| 0.999 | 0.8 | 97.7% | 100.0% | 3.7% | 0.0199 | 3.50 |
| 0.999 | 0.9 | 98.0% | 100.0% | 4.1% | 0.0199 | 3.50 |
| 0.999 | 0.99 | 99.0% | 100.0% | 5.3% | 0.0199 | 3.50 |
| 0.999 | 0.999 | 99.3% | 100.0% | 5.7% | 0.0199 | 3.50 |
| always | 0 | 94.6% | 100.0% | 0.0% | 0.0199 | 3.50 |
| always | 0.5 | 95.2% | 100.0% | 0.6% | 0.0199 | 3.50 |
| always | 0.8 | 97.7% | 100.0% | 3.7% | 0.0199 | 3.50 |
| always | 0.9 | 98.0% | 100.0% | 4.1% | 0.0199 | 3.50 |
| always | 0.99 | 99.0% | 100.0% | 5.3% | 0.0199 | 3.50 |
| always | 0.999 | 99.3% | 100.0% | 5.7% | 0.0199 | 3.50 |

</details>

<details><summary>openai</summary>

| t_encoder | t_llm | Auto-routed accuracy | Escalation | Abstention | USD per 1k | p95 latency (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 97.8% | 0.1% | 0.0% | 0.0016 | 0.42 |
| 0.5 | 0.5 | 97.8% | 0.1% | 0.0% | 0.0016 | 0.42 |
| 0.5 | 0.8 | 97.8% | 0.1% | 0.0% | 0.0016 | 0.42 |
| 0.5 | 0.9 | 97.8% | 0.1% | 0.0% | 0.0016 | 0.42 |
| 0.5 | 0.99 | 97.8% | 0.1% | 0.0% | 0.0016 | 0.42 |
| 0.5 | 0.999 | 97.8% | 0.1% | 0.0% | 0.0016 | 0.42 |
| 0.7 | 0 | 98.1% | 1.3% | 0.0% | 0.0057 | 0.43 |
| 0.7 | 0.5 | 98.1% | 1.3% | 0.0% | 0.0057 | 0.43 |
| 0.7 | 0.8 | 98.1% | 1.3% | 0.0% | 0.0057 | 0.43 |
| 0.7 | 0.9 | 98.1% | 1.3% | 0.0% | 0.0057 | 0.43 |
| 0.7 | 0.99 | 98.1% | 1.3% | 0.1% | 0.0057 | 0.43 |
| 0.7 | 0.999 | 98.2% | 1.3% | 0.2% | 0.0057 | 0.43 |
| 0.8 | 0 | 98.1% | 1.9% | 0.0% | 0.0078 | 0.44 |
| 0.8 | 0.5 | 98.1% | 1.9% | 0.0% | 0.0078 | 0.44 |
| 0.8 | 0.8 | 98.1% | 1.9% | 0.0% | 0.0078 | 0.44 |
| 0.8 | 0.9 | 98.1% | 1.9% | 0.0% | 0.0078 | 0.44 |
| 0.8 | 0.99 | 98.2% | 1.9% | 0.2% | 0.0078 | 0.44 |
| 0.8 | 0.999 | 98.3% | 1.9% | 0.3% | 0.0078 | 0.44 |
| 0.9 | 0 | 97.9% | 2.9% | 0.0% | 0.0112 | 0.47 |
| 0.9 | 0.5 | 97.9% | 2.9% | 0.0% | 0.0112 | 0.47 |
| 0.9 | 0.8 | 97.9% | 2.9% | 0.0% | 0.0112 | 0.47 |
| 0.9 | 0.9 | 97.9% | 2.9% | 0.0% | 0.0112 | 0.47 |
| 0.9 | 0.99 | 98.2% | 2.9% | 0.4% | 0.0112 | 0.47 |
| 0.9 | 0.999 | 98.4% | 2.9% | 0.6% | 0.0112 | 0.47 |
| 0.95 | 0 | 97.6% | 3.9% | 0.0% | 0.0147 | 0.50 |
| 0.95 | 0.5 | 97.6% | 3.9% | 0.0% | 0.0147 | 0.50 |
| 0.95 | 0.8 | 97.7% | 3.9% | 0.1% | 0.0147 | 0.50 |
| 0.95 | 0.9 | 97.7% | 3.9% | 0.1% | 0.0147 | 0.50 |
| 0.95 | 0.99 | 98.0% | 3.9% | 0.5% | 0.0147 | 0.50 |
| 0.95 | 0.999 | 98.2% | 3.9% | 0.7% | 0.0147 | 0.50 |
| 0.98 | 0 | 96.8% | 6.8% | 0.0% | 0.0246 | 0.90 |
| 0.98 | 0.5 | 97.0% | 6.8% | 0.2% | 0.0246 | 0.90 |
| 0.98 | 0.8 | 97.2% | 6.8% | 0.4% | 0.0246 | 0.90 |
| 0.98 | 0.9 | 97.2% | 6.8% | 0.4% | 0.0246 | 0.90 |
| 0.98 | 0.99 | 97.7% | 6.8% | 1.0% | 0.0246 | 0.90 |
| 0.98 | 0.999 | 98.0% | 6.8% | 1.3% | 0.0246 | 0.90 |
| 0.99 | 0 | 94.6% | 16.1% | 0.0% | 0.0564 | 1.02 |
| 0.99 | 0.5 | 94.9% | 16.1% | 0.3% | 0.0564 | 1.02 |
| 0.99 | 0.8 | 95.3% | 16.1% | 0.7% | 0.0564 | 1.02 |
| 0.99 | 0.9 | 95.6% | 16.1% | 1.0% | 0.0564 | 1.02 |
| 0.99 | 0.99 | 96.5% | 16.1% | 2.1% | 0.0564 | 1.02 |
| 0.99 | 0.999 | 97.5% | 16.1% | 3.1% | 0.0564 | 1.02 |
| 0.995 | 0 | 92.1% | 35.5% | 0.0% | 0.1229 | 1.14 |
| 0.995 | 0.5 | 92.4% | 35.5% | 0.3% | 0.1229 | 1.14 |
| 0.995 | 0.8 | 93.1% | 35.5% | 1.1% | 0.1229 | 1.14 |
| 0.995 | 0.9 | 93.5% | 35.5% | 1.5% | 0.1229 | 1.14 |
| 0.995 | 0.99 | 94.6% | 35.5% | 2.7% | 0.1229 | 1.14 |
| 0.995 | 0.999 | 96.0% | 35.5% | 4.2% | 0.1229 | 1.14 |
| 0.999 | 0 | 87.8% | 100.0% | 0.0% | 0.3438 | 1.28 |
| 0.999 | 0.5 | 88.3% | 100.0% | 0.6% | 0.3438 | 1.28 |
| 0.999 | 0.8 | 90.0% | 100.0% | 2.4% | 0.3438 | 1.28 |
| 0.999 | 0.9 | 91.1% | 100.0% | 3.6% | 0.3438 | 1.28 |
| 0.999 | 0.99 | 92.8% | 100.0% | 5.5% | 0.3438 | 1.28 |
| 0.999 | 0.999 | 94.7% | 100.0% | 7.4% | 0.3438 | 1.28 |
| always | 0 | 87.8% | 100.0% | 0.0% | 0.3438 | 1.28 |
| always | 0.5 | 88.3% | 100.0% | 0.6% | 0.3438 | 1.28 |
| always | 0.8 | 90.0% | 100.0% | 2.4% | 0.3438 | 1.28 |
| always | 0.9 | 91.1% | 100.0% | 3.6% | 0.3438 | 1.28 |
| always | 0.99 | 92.8% | 100.0% | 5.5% | 0.3438 | 1.28 |
| always | 0.999 | 94.7% | 100.0% | 7.4% | 0.3438 | 1.28 |

</details>

