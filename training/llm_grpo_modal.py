"""GRPO on top of the qwen-sft model, on a Modal L4 (phase 3, step 4).

    uv run modal run --detach training/llm_grpo_modal.py::main --smoke   # 64 prompts, 4 steps
    uv run modal run --detach training/llm_grpo_modal.py::main           # the full run, name "qwen-grpo"
    uv run modal run training/llm_grpo_modal.py::fetch --run qwen-grpo   # rewrite results/qwen_grpo_training.json

What is trained. The reference model of GRPO's KL term has to be `qwen-sft`, not the base model. A
PEFT model uses "adapter off" as its reference, so continuing to train the SFT adapter would pull
the policy back towards zero-shot Qwen. Instead the trainer loads the merged BF16 `qwen-sft`
model (`qwen-sft/merged`, saved in step 2) and trains a new rank-16 LoRA on it. Adapter off is then
`qwen-sft`. At the end the SFT adapter and the new one are stacked into one rank-32 adapter
(`training.llm_data.stack_lora`: exactly W + B1 A1 + B2 A2), so vLLM can serve `qwen-grpo` on the
plain base weights next to `qwen` and `qwen-sft`.

Files in the `qwen-models` Volume, under `<run>/`: `adapter` (stacked, the one to serve), `grpo_adapter`
(the new LoRA alone), `val_predictions.jsonl`, `grpo_state.json` and `training_summary.json`.
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

import modal

from training.llm_env import (BASE_MODEL, CPU_CORES, DATASET, GOLDEN_SHA256, MODELS_DIR, grpo_image,
                              hf_secret, models_volume, volumes)

app = modal.App("doc-router-qwen-grpo")

DEFAULT_RUN = "qwen-grpo"
SFT_RUN = "qwen-sft"
SEED = 0
MAX_PROMPT_LENGTH = 800  # the SFT examples: prompt + answer <= 788 tokens
MAX_COMPLETION_LENGTH = 48  # the answer is about 12 tokens, plus <|im_end|>
HPARAMS = dict(lora_r=16, lora_alpha=32, lora_dropout=0.0, learning_rate=2e-5, lr_scheduler="linear",
               warmup_ratio=0.1, weight_decay=0.001, optim="adamw_8bit", per_device_batch=8,
               grad_accum=4, num_generations=8, temperature=1.0, beta=0.04, max_steps=300,
               check_every=50, n_prompts=2000, max_share=0.5, n_pairs=5, k_sft=100, n_val=500, seed=SEED)
SMOKE = dict(n_prompts=64, max_steps=4, check_every=2, n_val=60)  # 4 steps use 16 of the 64 prompts
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
STATS_KEYS = ("reward", "reward_std", "kl", "frac_reward_zero_std", "completions/mean_length",
              "completions/clipped_ratio", "grad_norm", "learning_rate")


def config_id(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def stack_adapters(sft_dir: Path, grpo_dir: Path, out_dir: Path) -> None:
    """Write the adapter that adds the SFT LoRA and the GRPO LoRA, as one rank-32 PEFT adapter."""
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

    from training.llm_data import stack_lora, stack_lora_config

    def load(d: Path) -> dict:
        return {k: v.float().numpy() for k, v in load_file(str(d / "adapter_model.safetensors")).items()}

    stacked = stack_lora(load(sft_dir), load(grpo_dir))
    cfg = stack_lora_config(json.loads((sft_dir / "adapter_config.json").read_text()),
                            json.loads((grpo_dir / "adapter_config.json").read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.from_numpy(np.ascontiguousarray(v)).to(torch.bfloat16)
               for k, v in stacked.items()}, str(out_dir / "adapter_model.safetensors"),
              metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
              "merges.txt", "added_tokens.json", "chat_template.jinja"):
        if (sft_dir / f).exists():
            shutil.copy(sft_dir / f, out_dir / f)


@app.function(image=grpo_image, gpu="L4", cpu=CPU_CORES, volumes=volumes, secrets=[hf_secret],
              timeout=4 * 3600)
def train(run: str = DEFAULT_RUN, smoke: bool = False) -> dict:
    import unsloth  # noqa: F401  (must be imported before transformers and trl, which it patches)
    from importlib.metadata import version

    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel
    from vllm import SamplingParams

    from serving.client_classifier import messages
    from training.llm_data import (completion_text, grpo_prompt_positions, load_split, parse_answer,
                                   per_class_sample, reward, stopped_early, top_confused_pairs,
                                   validation_metrics)

    t_start = time.time()
    set_seed(SEED)
    hp = dict(HPARAMS, **({k: SMOKE[k] for k in ("n_prompts", "max_steps", "check_every", "n_val")} if smoke else {}))
    golden_path = Path("/root/data/golden_v1.jsonl")
    sha = hashlib.sha256(golden_path.read_bytes()).hexdigest()
    assert sha == GOLDEN_SHA256, f"golden set changed: {sha}"
    sft_dir = Path(MODELS_DIR) / SFT_RUN
    models_volume.reload()
    sft_summary = json.loads((sft_dir / "training_summary.json").read_text())
    assert not sft_summary["smoke"], "qwen-sft is a smoke run"

    # ---- data: the SFT split; prompts are train documents the SFT run did not use
    data = load_split(golden_path)
    texts, types, labels = data["texts"], data["types"], data["labels"]
    assert len(labels) == 60, f"expected 60 classes, got {len(labels)}"
    pool = data["train"]
    sft_used = [pool[j] for j in per_class_sample([types[i] for i in pool], hp["k_sft"], SEED)]
    assert len(sft_used) == sft_summary["train_examples"], "cannot rebuild the SFT sample"
    val_pos = data["val"][:hp["n_val"]]
    sft_val = [json.loads(line) for line in (sft_dir / "val_predictions.jsonl").read_text().splitlines()]
    sft_val = sft_val[:len(val_pos)]
    assert [r["pos"] for r in sft_val] == val_pos[:len(sft_val)], "validation documents changed"
    pairs = top_confused_pairs([r["gold"] for r in sft_val],
                               [parse_answer(r["raw"], labels) for r in sft_val], hp["n_pairs"])
    prompt_pos = grpo_prompt_positions(types, pool, sft_used, pairs, n=hp["n_prompts"],
                                       max_share=hp["max_share"], seed=SEED)
    confused = {c for pair in pairs for c in pair}
    share = float(np.mean([types[i] in confused for i in prompt_pos]))
    print(f"confused pairs {pairs}\n{len(prompt_pos)} prompts, {share:.0%} from those classes, "
          f"{len(val_pos)} validation documents", flush=True)
    assert not set(prompt_pos) & set(sft_used) and not set(prompt_pos) & set(data["val"])
    train_ds = Dataset.from_list([dict(prompt=messages(texts[i], labels), gold=types[i])
                                  for i in prompt_pos]).shuffle(seed=SEED)

    # ---- run directory: resume only a run with identical settings
    config = dict(hp, smoke=smoke, base=BASE_MODEL, sft=SFT_RUN, data=f"{DATASET}:train", labels=labels)
    run_dir = Path(MODELS_DIR) / run
    if not smoke and (run_dir / "config_id").exists() \
            and (run_dir / "config_id").read_text() == config_id(config):  # a smoke run is always fresh
        resume = get_last_checkpoint(str(run_dir))
    else:
        shutil.rmtree(run_dir, ignore_errors=True)
        resume = None
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_id").write_text(config_id(config))
    state_file = run_dir / "grpo_state.json"
    state = (json.loads(state_file.read_text()) if resume and state_file.exists()
             else dict(checks=[], best_f1=-1.0, best_step=None))
    print("resuming from", resume, "with", len(state["checks"]), "checks done") if resume \
        else print("fresh run in", run_dir, flush=True)

    # ---- model: the merged qwen-sft in BF16, a new LoRA on top, vLLM generation in the same process
    model, tok = FastLanguageModel.from_pretrained(
        str(sft_dir / "merged"), max_seq_length=MAX_PROMPT_LENGTH + MAX_COMPLETION_LENGTH,
        load_in_4bit=False, fast_inference=True, max_lora_rank=hp["lora_r"], gpu_memory_utilization=0.9)
    model = FastLanguageModel.get_peft_model(
        model, r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=hp["lora_dropout"],
        target_modules=TARGET_MODULES, bias="none", use_gradient_checkpointing="unsloth",
        random_state=SEED)

    # ---- validation by greedy decoding through vLLM with the current LoRA (not the golden set)
    val_prompts = [tok.apply_chat_template(messages(texts[i], labels), add_generation_prompt=True,
                                           tokenize=False) for i in val_pos]
    val_gold = [types[i] for i in val_pos]
    greedy = SamplingParams(temperature=0.0, max_tokens=MAX_COMPLETION_LENGTH, stop=[tok.eos_token],
                            logprobs=0)  # the sampled token's logprob shows whether the LoRA reaches vLLM
    scratch = run_dir / "lora-now"

    def validate(step: int) -> dict:
        model.save_lora(str(scratch))  # vLLM reads the adapter from disk
        lora = model.load_lora(str(scratch))
        outs = model.fast_generate(val_prompts, sampling_params=greedy, lora_request=lora)
        answers = [o.outputs[0].text for o in outs]
        logps = [lp[t].logprob for o in outs for t, lp in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)]
        metrics = dict(validation_metrics(val_gold, answers, labels), step=step,
                       mean_logprob=float(np.mean(logps)))
        if metrics["macro_f1"] > state["best_f1"]:
            state.update(best_f1=metrics["macro_f1"], best_step=step)
            shutil.rmtree(run_dir / "grpo_adapter", ignore_errors=True)
            shutil.copytree(scratch, run_dir / "grpo_adapter")
            (run_dir / "val_predictions.jsonl").write_text("".join(
                json.dumps(dict(pos=i, gold=g, raw=a), ensure_ascii=False) + "\n"
                for i, g, a in zip(val_pos, val_gold, answers)))
        state["checks"].append(metrics)
        state_file.write_text(json.dumps(state, indent=1))
        models_volume.commit()
        print(f"validation at step {step}:", json.dumps(metrics), flush=True)
        return metrics

    class Check(TrainerCallback):
        def on_step_end(self, args, tr_state, control, **kw):
            step = tr_state.global_step
            if step % hp["check_every"] == 0 and step not in {c["step"] for c in state["checks"]}:
                validate(step)
                if stopped_early([c["macro_f1"] for c in state["checks"]]):
                    print(f"validation macro-F1 fell twice in a row, stopping at step {step}", flush=True)
                    control.should_training_stop = True

    def label_reward(prompts, completions, gold, **kwargs) -> list[float]:
        return [reward(completion_text(c), g, labels) for c, g in zip(completions, gold, strict=True)]

    if not state["checks"]:
        base_check = validate(0)  # qwen-sft itself: the new LoRA is still all zeros
        assert smoke or base_check["macro_f1"] > sft_summary["validation"]["macro_f1"] - 0.03, \
            "the merged qwen-sft model does not reproduce the SFT validation score"

    args = GRPOConfig(
        output_dir=str(run_dir), seed=SEED, data_seed=SEED, bf16=True,
        learning_rate=hp["learning_rate"], lr_scheduler_type=hp["lr_scheduler"],
        warmup_ratio=hp["warmup_ratio"], weight_decay=hp["weight_decay"], optim=hp["optim"],
        per_device_train_batch_size=hp["per_device_batch"], gradient_accumulation_steps=hp["grad_accum"],
        num_generations=hp["num_generations"], temperature=hp["temperature"], beta=hp["beta"],
        max_prompt_length=MAX_PROMPT_LENGTH, max_completion_length=MAX_COMPLETION_LENGTH,
        vllm_sampling_params=SamplingParams(top_p=1.0, top_k=-1, seed=SEED, stop=[tok.eos_token],
                                            include_stop_str_in_output=True),
        max_steps=hp["max_steps"], logging_steps=1, save_strategy="steps", save_steps=hp["check_every"],
        save_total_limit=2, report_to="none")
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[label_reward], args=args,
                          train_dataset=train_ds, callbacks=[Check()])

    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    train_seconds = time.time() - t_train
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    if not any(c["step"] == result.global_step for c in state["checks"]):
        validate(result.global_step)  # the last step, if it was not a check step
    steps_log = [dict(step=h["step"], **{k: h[k] for k in STATS_KEYS if k in h})
                 for h in trainer.state.log_history if "reward" in h]

    # ---- the adapter to serve: the best-validated GRPO LoRA stacked on the SFT adapter
    stack_adapters(sft_dir / "adapter", run_dir / "grpo_adapter", run_dir / "adapter")
    shutil.rmtree(scratch, ignore_errors=True)

    zero_var = [s["frac_reward_zero_std"] for s in steps_log if "frac_reward_zero_std" in s]
    first = state["checks"][0]
    best = max(state["checks"], key=lambda c: c["macro_f1"])
    summary = dict(
        run=run, smoke=smoke, date=time.strftime("%Y-%m-%d"), hparams=hp, base_model=BASE_MODEL,
        start_from=f"{SFT_RUN}/merged (BF16), new LoRA r={hp['lora_r']}, stacked onto {SFT_RUN}/adapter",
        confused_pairs=pairs, prompts=len(prompt_pos), confused_class_share=share,
        val_docs=len(val_pos), steps=result.global_step, stopped_early=result.global_step < hp["max_steps"],
        train_loss=result.training_loss, steps_log=steps_log,
        mean_frac_zero_variance_groups=float(np.mean(zero_var)) if zero_var else None,
        checks=state["checks"], baseline_validation=first, best_validation=best,
        selected_step=state["best_step"], train_seconds=train_seconds, peak_gpu_memory_gib=peak_gib,
        function_seconds=time.time() - t_start, gpu="L4", cpu_cores=CPU_CORES, golden_sha256=sha,
        versions={p: version(p) for p in ("unsloth", "unsloth_zoo", "trl", "transformers", "torch", "vllm",
                                          "peft", "bitsandbytes", "datasets")})
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=1))
    models_volume.commit()
    print(json.dumps({k: summary[k] for k in ("steps", "stopped_early", "selected_step", "baseline_validation",
                                              "best_validation", "mean_frac_zero_variance_groups",
                                              "train_seconds", "peak_gpu_memory_gib", "function_seconds")},
                     indent=1))
    return summary


def write_summary(summary: dict, out: Path) -> None:
    """Add the cost, using the prices in serving/cost_analysis.py, and write the committed summary."""
    from serving.cost_analysis import modal_per_s

    summary["usd"] = modal_per_s(summary["cpu_cores"], 0.0) * summary["function_seconds"]
    summary["usd_basis"] = (f"{summary['function_seconds']:.0f} s of L4 + {summary['cpu_cores']} cores "
                            "(whole function, including data preparation, validation and saving)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {out}: {summary['function_seconds']:.0f} s, US${summary['usd']:.2f}")


@app.local_entrypoint()
def main(run: str = DEFAULT_RUN, smoke: bool = False) -> None:
    run = f"{run}-smoke" if smoke else run  # never overwrite the real adapter with a smoke test
    summary = train.remote(run=run, smoke=smoke)
    write_summary(summary, Path("results") / ("qwen_grpo_smoke.json" if smoke else "qwen_grpo_training.json"))


@app.local_entrypoint()
def fetch(run: str = DEFAULT_RUN) -> None:
    """Rewrite results/qwen_grpo_training.json from the run's summary on the Volume."""
    vol = modal.Volume.from_name("qwen-models")
    summary = json.loads(b"".join(vol.read_file(f"{run}/training_summary.json")))
    write_summary(summary, Path("results/qwen_grpo_training.json"))
