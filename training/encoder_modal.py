"""Fine-tune xlm-roberta-base on the training split, on a Modal L4.

    uv run modal run --detach training/encoder_modal.py::main --smoke    # 6,400 docs, 200 steps: checks the pipeline
    uv run modal run --detach training/encoder_modal.py::main      # the full run, run name "encoder"
    uv run modal run training/encoder_modal.py::fetch --run encoder  # rewrite results/encoder_training.json

The model, checkpoints and training_summary.json go to the `encoder-models` Volume (<run>/final).
A run restarts from its last checkpoint if it was interrupted with the same settings.
"""

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import modal

from training.modal_env import (BASE_MODEL, CPU_CORES, DATASET, DEFAULT_RUN, GOLDEN_SHA256,
                                MAX_LENGTH, MODELS_DIR, hf_secret, image, models_volume, volumes)

app = modal.App("doc-router-encoder-train")

HPARAMS = dict(learning_rate=2e-5, warmup_ratio=0.1, weight_decay=0.01, batch_size=32,
               max_epochs=3, early_stopping_patience=1, max_length=MAX_LENGTH, seed=0)
SMOKE = dict(n_train=6400, n_val=500, max_steps=200, pool=9000)
GUARD_STEP = 800  # a model that learns is well below ln(classes) by now; one that collapsed is not


def config_id(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


@app.function(image=image, gpu="L4", cpu=CPU_CORES, volumes=volumes, secrets=[hf_secret],
              timeout=3 * 3600)
def train(run: str = DEFAULT_RUN, smoke: bool = False) -> dict:
    import numpy as np
    import torch
    from datasets import Dataset, load_dataset
    from sklearn.metrics import f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)
    from transformers.trainer_utils import get_last_checkpoint

    from eval.metrics import accuracy, expected_calibration_error, macro_f1
    from training.common import (SEED, fit_temperature, label_list, leaking_positions, nll,
                                 softmax, split_train_val)
    from training.modal_env import load_model, predict_logits

    t_start = time.time()
    set_seed(SEED)
    golden_path = Path("/root/data/golden_v1.jsonl")
    sha = hashlib.sha256(golden_path.read_bytes()).hexdigest()
    assert sha == GOLDEN_SHA256, f"golden set changed: {sha}"
    golden = [json.loads(line) for line in golden_path.read_text(encoding="utf-8").splitlines()]

    # ---- data
    ds = load_dataset(DATASET)
    train_all = ds["train"].shuffle(seed=SEED)
    if smoke:
        train_all = train_all.select(range(SMOKE["pool"]))  # enough docs for every class to reach the split
    texts, types = list(train_all["generated_text"]), list(train_all["document_type"])
    labels = label_list(list(ds["train"]["document_type"]))
    assert len(labels) == 60, f"expected 60 classes, got {len(labels)}"
    label_id = {c: i for i, c in enumerate(labels)}

    leaks = leaking_positions(texts, [d["text"] for d in golden])
    llm_sample = ds["test"].shuffle(seed=SEED).select(range(1000))["generated_text"]
    llm_overlap = len(leaking_positions(texts, list(llm_sample)))  # reported, not dropped
    keep = [i for i in range(len(texts)) if i not in leaks]
    texts, types = [texts[i] for i in keep], [types[i] for i in keep]
    tr_pos, va_pos = split_train_val(types)
    if smoke:
        tr_pos, va_pos = tr_pos[:SMOKE["n_train"]], va_pos[:SMOKE["n_val"]]
    print(f"train docs {len(texts)} (dropped {len(leaks)} near-duplicates of golden; "
          f"{llm_overlap} are near-duplicates of the LLM sample, kept) -> "
          f"train {len(tr_pos)}, validation {len(va_pos)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    probe = tokenizer([texts[i] for i in tr_pos[:2000]], truncation=False)["input_ids"]
    lengths = np.array([len(x) for x in probe])
    token_stats = dict(p50=int(np.percentile(lengths, 50)), p95=int(np.percentile(lengths, 95)),
                       max=int(lengths.max()), share_truncated=float((lengths > MAX_LENGTH).mean()))
    print("token lengths (2,000 train docs):", token_stats, flush=True)

    def encode(pos: list[int]) -> Dataset:
        enc = tokenizer([texts[i] for i in pos], truncation=True, max_length=MAX_LENGTH)
        return Dataset.from_dict({"input_ids": enc["input_ids"],
                                  "attention_mask": enc["attention_mask"],
                                  "length": [len(x) for x in enc["input_ids"]],
                                  "labels": [label_id[types[i]] for i in pos]})

    train_ds, val_ds = encode(tr_pos), encode(va_pos)

    # ---- run directory: resume only a run with identical settings
    config = dict(HPARAMS, smoke=smoke, n_train=len(tr_pos), n_val=len(va_pos), base=BASE_MODEL,
                  data=f"{DATASET}:train", labels=labels)
    run_dir = MODELS_DIR / run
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
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label_id)
    steps_per_epoch = math.ceil(len(tr_pos) / HPARAMS["batch_size"])
    eval_every = SMOKE["max_steps"] if smoke else steps_per_epoch  # once per epoch
    args = TrainingArguments(
        output_dir=str(run_dir), seed=SEED, data_seed=SEED, bf16=True,
        learning_rate=HPARAMS["learning_rate"], warmup_ratio=HPARAMS["warmup_ratio"],
        weight_decay=HPARAMS["weight_decay"], lr_scheduler_type="linear",
        per_device_train_batch_size=HPARAMS["batch_size"], per_device_eval_batch_size=64,
        num_train_epochs=HPARAMS["max_epochs"], max_steps=SMOKE["max_steps"] if smoke else -1,
        group_by_length=True, dataloader_num_workers=2,
        eval_strategy="steps", eval_steps=eval_every, save_strategy="steps", save_steps=eval_every,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True, logging_steps=10 if smoke else 50, report_to="none")

    def compute_metrics(p) -> dict:
        pred = p.predictions.argmax(-1)
        return dict(accuracy=float((pred == p.label_ids).mean()),
                    macro_f1=float(f1_score(p.label_ids, pred, labels=range(len(labels)),
                                            average="macro", zero_division=0)))

    class Guard(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            loss = (logs or {}).get("loss")
            if loss is not None and state.global_step >= GUARD_STEP and loss > 0.9 * math.log(len(labels)):
                raise RuntimeError(f"training loss {loss:.2f} at step {state.global_step} is near "
                                   f"chance ({math.log(len(labels)):.2f}): the run collapsed")

        def on_save(self, args, state, control, **kw):
            models_volume.commit()  # an interrupted run can resume from this checkpoint

    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      processing_class=tokenizer,
                      data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
                      compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(HPARAMS["early_stopping_patience"]), Guard()])
    check = va_pos[:64]
    t_train = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    train_seconds = time.time() - t_train
    best_checkpoint = trainer.state.best_model_checkpoint
    history = [h for h in trainer.state.log_history if "eval_macro_f1" in h]

    # ---- validation metrics and temperature
    out = trainer.predict(val_ds)
    logits, gold = out.predictions.astype(np.float64), out.label_ids
    temperature = fit_temperature(logits, gold)
    conf, ok = softmax(logits).max(-1), logits.argmax(-1) == gold
    conf_cal = softmax(logits, temperature).max(-1)
    val = dict(accuracy=accuracy(list(ok)),
               macro_f1=macro_f1([labels[g] for g in gold], [labels[p] for p in logits.argmax(-1)], labels),
               ece=expected_calibration_error(list(conf), list(ok)),
               ece_temperature_scaled=expected_calibration_error(list(conf_cal), list(ok)),
               nll=nll(logits, gold), nll_temperature_scaled=nll(logits, gold, temperature))

    # ---- save, reload from disk, and check the saved model gives the same answers
    final = run_dir / "final"
    trainer.model.eval()
    before, _, _ = predict_logits(trainer.model, tokenizer, [texts[i] for i in check], batch_size=32)
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    (final / "metadata.json").write_text(json.dumps(
        dict(labels=labels, temperature=temperature, base_model=BASE_MODEL, max_length=MAX_LENGTH,
             config_id=config_id(config)), indent=1))
    del trainer, model
    torch.cuda.empty_cache()
    model, tokenizer, meta = load_model(run)
    after, _, _ = predict_logits(model, tokenizer, [texts[i] for i in check], batch_size=32)
    agree = float((after.argmax(-1) == before.argmax(-1)).mean())
    max_dl = float(np.abs(after - before).max())  # same weights, same path: should be ~0
    print(f"reload check: {agree:.0%} same labels, max logit difference {max_dl:.5f}", flush=True)
    assert agree == 1.0 and max_dl < 1e-2, "the saved model does not reproduce the trained one"

    summary = dict(
        run=run, smoke=smoke, date=time.strftime("%Y-%m-%d"), hparams=HPARAMS, base_model=BASE_MODEL,
        train_docs=len(tr_pos), val_docs=len(va_pos), dropped_golden_near_duplicates=len(leaks),
        train_near_duplicates_of_llm_sample=llm_overlap, token_lengths=token_stats,
        epochs_run=round(result.metrics.get("epoch", result.global_step / steps_per_epoch), 2),
        steps=result.global_step, best_checkpoint=best_checkpoint, eval_history=history,
        train_loss=result.training_loss, validation=val, temperature=temperature,
        reload_check=dict(agreement=agree, max_logit_diff=max_dl),
        train_seconds=train_seconds, train_samples_per_second=result.metrics.get("train_samples_per_second"),
        function_seconds=time.time() - t_start, gpu="L4",
        cpu_cores=CPU_CORES, golden_sha256=sha)
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=1))
    models_volume.commit()
    print(json.dumps({k: summary[k] for k in ("steps", "epochs_run", "validation", "temperature",
                                              "train_seconds", "function_seconds")}, indent=1))
    return summary


def write_summary(summary: dict, out: Path) -> None:
    """Add the cost, using the prices in serving/cost_analysis.py, and write the committed summary."""
    from serving.cost_analysis import modal_per_s

    summary["usd"] = modal_per_s(summary["cpu_cores"], 0.0) * summary["function_seconds"]
    summary["usd_basis"] = (f"{summary['function_seconds']:.0f} s of L4 + {summary['cpu_cores']} cores "
                            "(whole function, including data preparation and evaluation)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {out}: {summary['function_seconds']:.0f} s, US${summary['usd']:.2f}")


@app.local_entrypoint()
def main(run: str = DEFAULT_RUN, smoke: bool = False) -> None:
    run = f"{run}-smoke" if smoke else run  # never overwrite the real model with a smoke test
    summary = train.remote(run=run, smoke=smoke)
    write_summary(summary, Path("results") / ("encoder_smoke.json" if smoke else "encoder_training.json"))


@app.local_entrypoint()
def fetch(run: str = DEFAULT_RUN) -> None:
    """Rewrite results/encoder_training.json from the run's summary on the Volume."""
    vol = modal.Volume.from_name("encoder-models")
    summary = json.loads(b"".join(vol.read_file(f"{run}/training_summary.json")))
    write_summary(summary, Path("results/encoder_training.json"))
