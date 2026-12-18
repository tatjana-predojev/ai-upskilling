import subprocess
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-4B-Instruct-2507"   # small, non-thinking, good at classification
PORT = 8000

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.35.0")
)
# cache model weights
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
# fine-tuned LoRA adapters (training/llm_sft_modal.py, llm_grpo_modal.py), served next to the base model
qwen_models = modal.Volume.from_name("qwen-models")
ADAPTERS_DIR = Path("/qwen-models")
ADAPTERS = {"qwen-sft": "qwen-sft/adapter",  # served name -> folder in the Volume
            "qwen-grpo": "qwen-grpo/adapter"}  # qwen-sft stacked with the GRPO LoRA (training/llm_grpo_modal.py)
MAX_LORA_RANK = 32  # qwen-sft has rank 16, qwen-grpo 32 (the two LoRAs stacked)

app = modal.App("doc-router-vllm")

@app.server(
    image=image,
    gpu="L4",
    port=PORT,
    min_containers=1,
    scaledown_window=5 * 60,
    startup_timeout=30 * 60,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache,
             str(ADAPTERS_DIR): qwen_models.read_only()},
    secrets=[modal.Secret.from_name("huggingface")],
)
class Server:
    @modal.enter()
    def start(self):
        adapters = {name: ADAPTERS_DIR / path for name, path in ADAPTERS.items()
                    if (ADAPTERS_DIR / path / "adapter_config.json").exists()}
        lora = (["--enable-lora", "--max-lora-rank", str(MAX_LORA_RANK), "--lora-modules",
                 *[f"{name}={path}" for name, path in adapters.items()]] if adapters else [])
        self.proc = subprocess.Popen([
            "vllm", "serve", MODEL,
            "--served-model-name", "qwen",
            "--host", "0.0.0.0", "--port", str(PORT),
            "--max-model-len", "8192",
            "--gpu-memory-utilization", "0.90",
            "--enable-prefix-caching",
            # No --quantization fp8 (used for the Phase 1 and 2 `qwen` results): the adapters were
            # trained on a 4-bit base, and BF16 keeps the base weights plain under LoRA.
            *lora,
        ])

    @modal.exit()
    def stop(self):
        self.proc.terminate()