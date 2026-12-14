import subprocess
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

app = modal.App("doc-router-vllm")

@app.server(
    image=image,
    gpu="L4",
    port=PORT,
    min_containers=1,
    scaledown_window=5 * 60,
    startup_timeout=30 * 60,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("huggingface")],
)
class Server:
    @modal.enter()
    def start(self):
        self.proc = subprocess.Popen([
            "vllm", "serve", MODEL,
            "--served-model-name", "qwen",
            "--host", "0.0.0.0", "--port", str(PORT),
            "--max-model-len", "8192",
            "--gpu-memory-utilization", "0.90",
            "--enable-prefix-caching",
            "--quantization", "fp8",
        ])

    @modal.exit()
    def stop(self):
        self.proc.terminate()