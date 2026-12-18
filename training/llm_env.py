"""What the Qwen fine-tuning apps share: the image (pinned Unsloth stack), the Volume and the paths."""

import modal

from training.modal_env import CPU_CORES, DATASET, GOLDEN_SHA256, hf_cache, hf_secret  # noqa: F401

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # the same weights `qwen` serves; Unsloth quantizes on load
MODELS_DIR = "/qwen-models"  # the Volume mount; one folder per run: <run>/adapter, <run>/merged
VOLUME_NAME = "qwen-models"

# Versions from Unsloth's Qwen3-4B-Instruct notebook (transformers 4.57.6, trl 0.22.2, datasets 4.3.0)
# and a uv resolution of unsloth 2026.12.9 on 2026-12-17. litellm and python-dotenv are here only
# because serving/client_classifier.py, which holds the prompt, imports them.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")  # triton compiles small C stubs at run time
    .uv_pip_install("unsloth==2026.12.9", "unsloth_zoo==2026.12.7", "trl==0.22.2",
                    "transformers==4.57.6", "datasets==4.3.0", "torch==2.14.1", "peft==0.22.0",
                    "bitsandbytes==0.51.0", "accelerate==1.16.0", "litellm==1.113.3",
                    "python-dotenv==1.2.4", "datasketch==2.0.0", "scikit-learn==1.10.0", "scipy==1.18.1")
    .env({"PYTHONPATH": "/root", "HF_HOME": "/root/.cache/huggingface",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("eval", "/root/eval", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("serving", "/root/serving", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("training", "/root/training", ignore=["__pycache__", "*.pyc"])
    .add_local_file("data/golden_v1.jsonl", "/root/data/golden_v1.jsonl")
)

# GRPO generates with vLLM inside the training process (Unsloth `fast_inference`), so it needs vLLM,
# and vLLM 0.15.1 (the version in Unsloth's Qwen3 GRPO notebook) pins torch==2.9.1. The SFT image
# above has torch 2.14.1, which no vLLM release supports, so GRPO gets its own image. Resolved
# together with `uv pip compile` on 2026-12-18; flashinfer, xformers and triton follow from vLLM.
grpo_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .uv_pip_install("unsloth==2026.12.9", "unsloth_zoo==2026.12.7", "trl==0.22.2",
                    "transformers==4.57.6", "datasets==4.3.0", "torch==2.9.1", "vllm==0.15.1",
                    "peft==0.22.0", "bitsandbytes==0.51.0", "accelerate==1.16.0", "litellm==1.113.3",
                    "python-dotenv==1.2.4", "datasketch==2.0.0", "scikit-learn==1.10.0", "scipy==1.18.1")
    .env({"PYTHONPATH": "/root", "HF_HOME": "/root/.cache/huggingface",
          "TOKENIZERS_PARALLELISM": "false",
          "UNSLOTH_VLLM_STANDBY": "1"})  # vLLM and training share GPU memory; set before Unsloth loads
    .add_local_dir("eval", "/root/eval", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("serving", "/root/serving", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("training", "/root/training", ignore=["__pycache__", "*.pyc"])
    .add_local_file("data/golden_v1.jsonl", "/root/data/golden_v1.jsonl")
)
models_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
volumes = {MODELS_DIR: models_volume, "/root/.cache/huggingface": hf_cache}
