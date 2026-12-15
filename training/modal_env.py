"""What the encoder's training and serving apps share: image, volumes, and the model I/O helpers."""

import json
import time
from pathlib import Path

import modal

BASE_MODEL = "FacebookAI/xlm-roberta-base"
DATASET = "gretelai/synthetic_pii_finance_multilingual"
GOLDEN_SHA256 = "9530d1fc45ca2451b2c5ebee9911746aafbad44b3a1f362b5d8190b4e564951b"
MAX_LENGTH = 512
MODELS_DIR = Path("/models")  # the Volume mount; one folder per run, the model in <run>/final
DEFAULT_RUN = "encoder"
CPU_CORES = 4  # physical cores billed for training and serving; cost_analysis.py prices them

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.9.1", "transformers==4.57.6", "accelerate==1.16.0", "datasets==4.8.5",
                    "datasketch==2.0.0", "scikit-learn==1.10.0", "scipy", "numpy")
    .env({"PYTHONPATH": "/root", "HF_HOME": "/root/.cache/huggingface",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("eval", "/root/eval", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("training", "/root/training", ignore=["__pycache__", "*.pyc"])
    .add_local_file("data/golden_v1.jsonl", "/root/data/golden_v1.jsonl")
)
models_volume = modal.Volume.from_name("encoder-models", create_if_missing=True)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")
volumes = {str(MODELS_DIR): models_volume, "/root/.cache/huggingface": hf_cache}


def load_model(run: str):
    """(model, tokenizer, metadata) of <run>/final on the GPU, in eval mode."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = MODELS_DIR / run / "final"
    meta = json.loads((path / "metadata.json").read_text())
    model = AutoModelForSequenceClassification.from_pretrained(path).to("cuda").eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    assert labels == meta["labels"], "label order in the model config differs from metadata.json"
    return model, AutoTokenizer.from_pretrained(path), meta


def predict_logits(model, tokenizer, texts: list[str], batch_size: int,
                   max_length: int = MAX_LENGTH):
    """Logits [n, classes] in input order, plus the seconds each document's batch took.

    Batches hold documents of similar length. A batch's seconds cover tokenizing, the forward pass and
    getting the logits back, not model loading or the network.
    """
    import numpy as np
    import torch

    from training.common import batches, order_by_length, restore_order

    order = order_by_length(texts)
    logits, seconds, sizes = [], [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in batches(len(texts), batch_size):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enc = tokenizer([texts[order[i]] for i in b], truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt").to("cuda")
            out = model(**enc).logits.float().cpu().numpy()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            logits.append(out)
            seconds += [dt] * len(b)
            sizes += [len(b)] * len(b)
    return (np.concatenate(logits)[np.argsort(order)] if len(texts) else np.zeros((0, 0)),
            restore_order(order, seconds), restore_order(order, sizes))
