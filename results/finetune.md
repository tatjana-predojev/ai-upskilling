# Fine-tuning Qwen3-4B: what it bought

Same base model, prompt and JSON schema as `qwen`, served on the same vLLM server. Numbers are from
[`leaderboard.md`](leaderboard.md) (golden set, 300 documents) and
[`comparison_llm1000.md`](comparison_llm1000.md) (1,000-document sample).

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
