# Fine-tuning Qwen3-4B: what it bought

The question: does fine-tuning close the gap between the self-hosted LLM and the fine-tuned encoder?
`qwen-sft` is the same `Qwen/Qwen3-4B-Instruct-2507` with a QLoRA adapter trained on 6,000 `train`
examples (100 per class); `qwen-grpo` adds a GRPO pass on top. Both are served by the same vLLM server
as `qwen`, with the same prompt and JSON schema, and scored with the same harness. Everything below is
generated from [`leaderboard.md`](leaderboard.md) (golden set, 300 documents),
[`comparison_llm1000.md`](comparison_llm1000.md) (1,000-document sample) and the
`results/*_training.json` files.

## Final table

Golden set (300 documents) for quality, calibration, latency and cost; the 1,000-document sample for
throughput and a second macro-F1.

| Model | Accuracy | Macro-F1 | ECE | p95 latency (ms) | USD per 1k docs | Macro-F1 (1,000 docs) | Docs/s (1,000 docs) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen`: Qwen3-4B, zero-shot | 72.7% | 0.715 | 0.235 | 2,457 | 0.0138 | 0.727 | 15.7 |
| `qwen-sft`: Qwen3-4B + LoRA (SFT) | 96.0% | 0.954 | 0.020 | 3,276 | 0.0194 | 0.935 | 11.8 |
| `qwen-grpo`: Qwen3-4B + LoRA (SFT + GRPO) | 95.3% | 0.948 | 0.035 | 3,405 | 0.0204 | 0.933 | 10.9 |
| `encoder`: xlm-roberta-base, fine-tuned | 96.0% | 0.955 | 0.022 | 400 | 0.0013 | 0.972 | 199.7 |
| `openai`: gpt-4.1-mini, zero-shot | 83.3% | 0.807 | 0.144 | 1,146 | 0.3435 | 0.835 | 45.9 |
| TF-IDF + LightGBM (reference) | 96.0% | 0.952 | 0.025 | 3 | <0.0001 (est.) | - | - |

How to read it:

- The golden set has 4 to 7 documents per class. One document is 0.3 points of accuracy, so 96.0%
  against 95.3% is two documents.
- LLM latency was measured with 32 requests in flight, the encoder's with one document per call and
  LightGBM's on a laptop CPU, so latency is not like for like. Docs/s for the LLMs is wall time at 32 in
  flight; for the encoder it is batched L4 seconds.
- `qwen` was measured on a server with FP8 quantization, the two adapters without it (BF16 base
  weights plus the adapter). On the BF16 server `qwen` was 35% slower at p50 (2.52 s against 1.87 s on
  the golden set), so part of the fine-tuned models' extra latency is the server and not the adapter.
  The adapters add about 10% latency on top. The `qwen-grpo` adapter has rank 32 (the SFT and GRPO LoRAs
  stacked) and `qwen-sft` was timed with the server at rank 16, so those two are not strictly like for like.
- ECE is the gap between confidence and accuracy; 0 is best.

## Training cost

| Model | Trained on | GPU | Time | USD |
| --- | --- | --- | --- | --- |
| `qwen-sft` | 6,000 examples (100 per class), 1 epoch | Modal L4 | 33 min | 0.52 |
| `qwen-grpo` | 200 steps of 32 samples, on top of `qwen-sft` | Modal L4 | 38 min | 0.59 |
| `qwen-grpo`, including its SFT start | | | | 1.11 |
| `encoder` | 45,311 documents, 3 epochs | Modal L4 | 31 min | 0.48 |
| TF-IDF + LightGBM | 50,346 documents | laptop CPU | about 40 min with logistic regression | 0 (no cloud cost) |
| `qwen`, `openai` | nothing (zero-shot) | - | - | 0 |

Time and USD are for the whole Modal function (data preparation, validation and saving included) at the
prices in `serving/cost_analysis.py`. Smoke runs and serving are not counted.

## Conclusion: fine-tune an LLM or an encoder?

For this task, the encoder. After SFT, Qwen3-4B reaches the encoder's quality on the golden set (macro-F1
0.954 against 0.955, accuracy 96.0% for both, ECE 0.020 against 0.022), and it is far ahead of the
zero-shot model it started from (72.7% accuracy) and of gpt-4.1-mini (83.3%), at about one eighteenth of
the API's cost per 1,000 documents (US$0.0194 against US$0.3435). But the encoder is better wherever the
two differ in a way that is not noise or setup:

- On the 1,000-document sample the encoder is ahead, 97.9% against 94.6% accuracy (macro-F1 0.972 against
  0.935), and its confidence is better calibrated (ECE 0.006 against 0.017).
- It costs about 14 to 15 times less per 1,000 documents (US$0.0013 against US$0.0186 to 0.0194), serves 17
  times more documents per second on the sample (199.7 against 11.8) and answers a request in about an
  eighth of the time (p95 400 ms against 3,276 ms on the golden set).
- Its training run is cheaper (US$0.48 against US$0.52) even though it learns from 7.5 times more
  examples.

Two limits on this conclusion. First, the comparison is not at equal data: the encoder saw all 45,311
training documents and `qwen-sft` 6,000 of them. We did not train either model at several data sizes, so
this work does not say how the two compare with 100 or 1,000 labelled documents, where an LLM that
already knows the task could do better. Second, TF-IDF + LightGBM also matches the encoder on the golden
set (macro-F1 0.952) for no cloud cost, so on this synthetic data none of the neural models is needed to
reach that quality; the encoder is the better of the neural ones.

What fine-tuning bought is large for Qwen (macro-F1 0.715 to 0.954 on the golden set, ECE 0.235 to
0.020) and what GRPO added on top is below.

## Did GRPO help when the label is already verifiable and SFT is already strong?

No. GRPO started from `qwen-sft` (macro-F1 0.943 on 500 held-out validation documents) and trained for
200 of 300 steps for US$0.59 of L4 time. Validation macro-F1 moved between 0.932 and 0.944 and fell at
steps 150 and 200, so the early stop ended the run. The best check, step 100, is 0.9443 against 0.9427
at step 0, a difference of under one document. On the golden set `qwen-grpo` is slightly worse than
`qwen-sft` (accuracy 95.3% against 96.0%, macro-F1 0.948 against 0.954; two documents of 300), and on the
1,000-document sample it is the same within noise (94.3% against 94.6%, macro-F1 0.933 against 0.935;
three documents). Calibration is worse: ECE went from 0.020 to 0.035 on the golden set and from 0.017 to
0.039 on the sample. The reason is visible in the run: the mean log-probability of the validation answers
rose from -0.0048 at step 0 to -0.0037 at step 100, so the model became more confident while its accuracy
did not change. The cause is that there was little to learn: 85.6% of the groups of 8 generations had
the same reward for every sample (mean over the 200 steps), so they gave no gradient. The mean training reward
only went from 0.930 (first 20 steps) to 0.936 (last 20), and the KL to `qwen-sft` stayed below 0.15.
With a 0/1 reward on a model that is already about 95% right, GRPO has few wrong samples to push on, and
the error that is left is scattered: on the golden set the only pair with more than one mistake is
Loan Application predicted as Credit Application (2 documents), and the other mistakes are single
documents between neighbouring classes (see [`figures/confused_pairs.md`](figures/confused_pairs.md)). SFT on 6,000 labelled examples did
the work (macro-F1 0.727 to 0.954 on the golden set); GRPO on top of it did not add to it.

Caveats: one run, seed 0, one learning rate (2e-5), at most 1,200 prompts seen. A larger run, a harder
prompt set or a reward that also scores confidence might behave differently; this one is the budget the
phase allowed. The 500 validation documents are the model-selection set, and the golden set has 4 to 7
documents per class, so a difference of one or two documents is not a result.
