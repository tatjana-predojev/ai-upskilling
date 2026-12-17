"""QLoRA SFT of Qwen3-4B-Instruct-2507 on the document types, on a Modal L4 (phase 3, step 2).

    uv run modal run --detach training/llm_sft_modal.py::main --smoke   # 300 examples, 30 steps
    uv run modal run --detach training/llm_sft_modal.py::main           # the full run, name "qwen-sft"
    uv run modal run training/llm_sft_modal.py::fetch --run qwen-sft    # rewrite results/qwen_sft_training.json

The adapter (<run>/adapter), the merged BF16 model (<run>/merged), the validation answers
(<run>/val_predictions.jsonl) and training_summary.json go to the `qwen-models` Volume. A run restarts
from its last checkpoint if it was interrupted with the same settings.
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

import modal

from training.llm_env import (BASE_MODEL, CPU_CORES, DATASET, GOLDEN_SHA256, MODELS_DIR, hf_secret,
                              image, models_volume, volumes)

app = modal.App("doc-router-qwen-train")

DEFAULT_RUN = "qwen-sft"
SEED = 0
HPARAMS = dict(lora_r=16, lora_alpha=32, lora_dropout=0.0, learning_rate=2e-4, lr_scheduler="cosine",
               warmup_ratio=0.03, weight_decay=0.01, optim="adamw_8bit", per_device_batch=8,
               grad_accum=2, epochs=1, k_per_class=100, max_seq_length=800, seed=SEED)
SMOKE = dict(k_per_class=5, max_steps=30, n_val=60)
N_VAL = 500  # validation documents scored by greedy decoding
N_RELOAD = 32  # documents used to check that the saved adapter gives the same answers
SAVE_STEPS = 50
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def config_id(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def greedy_answers(model, tokenizer, prompts: list[str], batch_size: int = 32,
                   max_new_tokens: int = 40) -> list[str]:
    """Raw greedy answers in input order (no schema: the model has to produce valid JSON itself)."""
    import torch

    from training.common import order_by_length, restore_order

    tokenizer.padding_side = "left"
    order = order_by_length(prompts)
    out: list[str] = []
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            batch = [prompts[i] for i in order[s:s + batch_size]]
            enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
            out += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return restore_order(order, out)


@app.function(image=image, gpu="L4", cpu=CPU_CORES, volumes=volumes, secrets=[hf_secret],
              timeout=3 * 3600)
def train(run: str = DEFAULT_RUN, smoke: bool = False) -> dict:
    import unsloth  # noqa: F401  (must be imported before transformers and trl, which it patches)
    from importlib.metadata import version

    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer, DataCollatorForSeq2Seq, TrainerCallback, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    from serving.client_classifier import messages
    from training.llm_data import (IGNORE, MAX_SEQ_LENGTH, load_split, per_class_sample, percentiles,
                                   sft_example, tokenize_example, validation_metrics)

    t_start = time.time()
    set_seed(SEED)
    golden_path = Path("/root/data/golden_v1.jsonl")
    sha = hashlib.sha256(golden_path.read_bytes()).hexdigest()
    assert sha == GOLDEN_SHA256, f"golden set changed: {sha}"
    assert HPARAMS["max_seq_length"] == MAX_SEQ_LENGTH

    # ---- data: the encoder's split, near-duplicates of golden and the LLM sample left out of train
    data = load_split(golden_path)
    texts, types, labels = data["texts"], data["types"], data["labels"]
    assert len(labels) == 60, f"expected 60 classes, got {len(labels)}"
    pool = data["train"]
    k = SMOKE["k_per_class"] if smoke else HPARAMS["k_per_class"]
    chosen = [pool[j] for j in per_class_sample([types[i] for i in pool], k, SEED)]
    n_val = SMOKE["n_val"] if smoke else N_VAL
    val_pos = data["val"][:n_val]
    print(f"train pool {len(pool)} (dropped {data['dropped_golden']} golden and "
          f"{data['dropped_llm_sample']} LLM-sample near-duplicates) -> {len(chosen)} examples "
          f"({k} per class), {len(val_pos)} validation documents", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenized = [tokenize_example(tokenizer, sft_example(texts[i], types[i], labels)) for i in chosen]
    lengths = [len(t["input_ids"]) for t in tokenized]
    token_stats = dict(percentiles(lengths), trained_tokens_per_example=float(
        np.mean([sum(y != IGNORE for y in t["labels"]) for t in tokenized])))
    print("example length in tokens:", token_stats, flush=True)
    train_ds = Dataset.from_list(tokenized)

    # ---- run directory: resume only a run with identical settings
    config = dict(HPARAMS, smoke=smoke, n_train=len(chosen), n_val=len(val_pos), base=BASE_MODEL,
                  data=f"{DATASET}:train", labels=labels)
    run_dir = Path(MODELS_DIR) / run
    models_volume.reload()
    if (run_dir / "config_id").exists() and (run_dir / "config_id").read_text() == config_id(config):
        resume = get_last_checkpoint(str(run_dir))
    else:
        shutil.rmtree(run_dir, ignore_errors=True)
        resume = None
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_id").write_text(config_id(config))
    print("resuming from", resume) if resume else print("fresh run in", run_dir, flush=True)

    # ---- model and trainer
    model, tok = FastLanguageModel.from_pretrained(BASE_MODEL, max_seq_length=MAX_SEQ_LENGTH,
                                                   load_in_4bit=True, dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=HPARAMS["lora_r"], lora_alpha=HPARAMS["lora_alpha"],
        lora_dropout=HPARAMS["lora_dropout"], target_modules=TARGET_MODULES, bias="none",
        use_gradient_checkpointing="unsloth", random_state=SEED, use_rslora=False)
    args = SFTConfig(
        output_dir=str(run_dir), seed=SEED, data_seed=SEED, bf16=True,
        learning_rate=HPARAMS["learning_rate"], lr_scheduler_type=HPARAMS["lr_scheduler"],
        warmup_ratio=HPARAMS["warmup_ratio"], weight_decay=HPARAMS["weight_decay"],
        optim=HPARAMS["optim"], per_device_train_batch_size=HPARAMS["per_device_batch"],
        gradient_accumulation_steps=HPARAMS["grad_accum"], num_train_epochs=HPARAMS["epochs"],
        max_steps=SMOKE["max_steps"] if smoke else -1, max_length=MAX_SEQ_LENGTH,
        logging_steps=5 if smoke else 10, save_strategy="steps", save_steps=SAVE_STEPS,
        save_total_limit=2, report_to="none", remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True})  # the examples are tokenized and masked above

    class Commit(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            models_volume.commit()  # an interrupted run can resume from this checkpoint

        def on_log(self, args, state, control, logs=None, **kw):
            loss = (logs or {}).get("loss")
            if loss is not None and not np.isfinite(loss):
                raise RuntimeError(f"training loss is {loss} at step {state.global_step}")

    trainer = SFTTrainer(
        model=model, args=args, train_dataset=train_ds, processing_class=tok, callbacks=[Commit()],
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=IGNORE,
                                             pad_to_multiple_of=8))
    batch = next(iter(trainer.get_train_dataloader()))
    share_trained = float((batch["labels"] != IGNORE).float().mean())
    print(f"first batch {tuple(batch['input_ids'].shape)}, {share_trained:.1%} of tokens carry loss",
          flush=True)
    assert 0 < share_trained < 0.1, "the loss mask looks wrong: prompt tokens must be ignored"

    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    train_seconds = time.time() - t_train
    history = trainer.state.log_history
    loss_curve = [dict(step=h["step"], loss=h["loss"], learning_rate=h.get("learning_rate"),
                       grad_norm=h.get("grad_norm")) for h in history if "loss" in h]
    peak_gib = torch.cuda.max_memory_allocated() / 2**30

    # ---- validation: greedy decoding of the answer on held-out train documents (not the golden set)
    FastLanguageModel.for_inference(model)
    prompts = [tok.apply_chat_template(messages(texts[i], labels), add_generation_prompt=True,
                                       tokenize=False) for i in val_pos]
    t_val = time.time()
    answers = greedy_answers(model, tok, prompts)
    val_seconds = time.time() - t_val
    gold = [types[i] for i in val_pos]
    val = validation_metrics(gold, answers, labels)
    print("validation:", json.dumps(val), flush=True)
    (run_dir / "val_predictions.jsonl").write_text("".join(
        json.dumps(dict(pos=i, gold=g, raw=a), ensure_ascii=False) + "\n"
        for i, g, a in zip(val_pos, gold, answers)))

    # ---- save the adapter and a merged BF16 copy, then check the adapter reloads to the same answers
    adapter, merged = run_dir / "adapter", run_dir / "merged"
    model.save_pretrained(str(adapter))
    tok.save_pretrained(str(adapter))
    model.save_pretrained_merged(str(merged), tok, save_method="merged_16bit")
    models_volume.commit()
    del trainer, model
    torch.cuda.empty_cache()
    model, tok = FastLanguageModel.from_pretrained(str(adapter), max_seq_length=MAX_SEQ_LENGTH,
                                                   load_in_4bit=True, dtype=None)
    FastLanguageModel.for_inference(model)
    again = greedy_answers(model, tok, prompts[:N_RELOAD])
    agree = float(np.mean([a == b for a, b in zip(again, answers[:N_RELOAD])]))
    print(f"reload check: {agree:.0%} identical answers on {len(again)} documents", flush=True)
    assert agree >= 0.95, "the saved adapter does not reproduce the trained model"

    steps_per_epoch = -(-len(chosen) // (HPARAMS["per_device_batch"] * HPARAMS["grad_accum"]))
    summary = dict(
        run=run, smoke=smoke, date=time.strftime("%Y-%m-%d"), hparams=HPARAMS, base_model=BASE_MODEL,
        train_docs_pool=len(pool), dropped_golden_near_duplicates=data["dropped_golden"],
        dropped_llm_sample_near_duplicates=data["dropped_llm_sample"], train_examples=len(chosen),
        val_docs=len(val_pos), token_lengths=token_stats, steps=result.global_step,
        steps_per_epoch=steps_per_epoch, train_loss=result.training_loss, loss_curve=loss_curve,
        validation=val, validation_seconds=val_seconds, reload_check=dict(agreement=agree, n=len(again)),
        train_seconds=train_seconds, peak_gpu_memory_gib=peak_gib,
        train_tokens_per_second=float(sum(lengths)) * result.global_step / (steps_per_epoch * train_seconds),
        function_seconds=time.time() - t_start, gpu="L4", cpu_cores=CPU_CORES, golden_sha256=sha,
        versions={p: version(p) for p in ("unsloth", "unsloth_zoo", "trl", "transformers", "torch",
                                          "peft", "bitsandbytes", "datasets")})
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=1))
    models_volume.commit()
    print(json.dumps({k: summary[k] for k in ("steps", "validation", "train_seconds", "peak_gpu_memory_gib",
                                              "train_tokens_per_second", "function_seconds")}, indent=1))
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
    write_summary(summary, Path("results") / ("qwen_sft_smoke.json" if smoke else "qwen_sft_training.json"))


@app.local_entrypoint()
def fetch(run: str = DEFAULT_RUN) -> None:
    """Rewrite results/qwen_sft_training.json from the run's summary on the Volume."""
    vol = modal.Volume.from_name("qwen-models")
    summary = json.loads(b"".join(vol.read_file(f"{run}/training_summary.json")))
    write_summary(summary, Path("results/qwen_sft_training.json"))
