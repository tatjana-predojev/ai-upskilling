"""The routing service on Modal, CPU only: app `doc-router-api`.

    uv run modal deploy router/serve_modal.py
    uv run modal app stop doc-router-api

The encoder runs on CPU inside this container, loaded from the `encoder-models` Volume. The escalation
call goes to the vLLM app (`doc-router-vllm`), which must be up for escalations to succeed; if it is
not, escalated documents go to review. Proxy auth is on (MODAL_PROXY_TOKEN). Each container writes its
own request log, with no document text, to the `router-logs` Volume.
Scales to zero, so it bills only while a container is up.
"""
import os
import threading
import time
from pathlib import Path

import modal
from dotenv import load_dotenv

load_dotenv()

CPU_CORES = 4  # physical cores; serving/cost_analysis.py ROUTER_CPU_CORES must equal this
MEMORY_MIB = 8192  # ROUTER_MEM_GIB x 1024
MODELS_DIR = Path("/models")
LOGS_DIR = Path("/logs")
ENCODER_RUN = "encoder"
COMMIT_EVERY_S = 2.0

app = modal.App("doc-router-api")
image = (
    modal.Image.debian_slim(python_version="3.12")
    # One install, so litellm cannot pull a newer tokenizers than transformers 4.57.6 accepts (<= 0.23.0).
    # CPU build of torch, and the transformers version the encoder was trained with.
    .uv_pip_install("torch==2.9.1", "transformers==4.57.6", "tokenizers>=0.22,<0.23", "fastapi>=0.168.1",
                    "opentelemetry-api", "litellm",
                    "httpx", "python-dotenv", "datasets", "numpy",
                    index_url="https://download.pytorch.org/whl/cpu", extra_index_url="https://pypi.org/simple")
    .env({"PYTHONPATH": "/root", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("router", "/root/router", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("serving", "/root/serving", ignore=["__pycache__", "*.pyc"])
    .add_local_file("data/queues.json", "/root/data/queues.json")
)
models_volume = modal.Volume.from_name("encoder-models")
logs_volume = modal.Volume.from_name("router-logs", create_if_missing=True)
secrets = [modal.Secret.from_dict({"MODAL_PROXY_TOKEN": os.getenv("MODAL_PROXY_TOKEN", "")})]


@app.cls(image=image, cpu=CPU_CORES, memory=MEMORY_MIB, secrets=secrets, scaledown_window=5 * 60,
         volumes={str(MODELS_DIR): models_volume.read_only(), str(LOGS_DIR): logs_volume})
@modal.concurrent(max_inputs=8)
class Router:
    @modal.enter()
    def start(self) -> None:
        from router.app import RequestLog, create_app
        from router.models import CpuEncoder, LlmEscalator

        self.dirty = threading.Event()
        threading.Thread(target=self.commit_loop, daemon=True).start()
        log = RequestLog(LOGS_DIR / f"requests-{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(3).hex()}.jsonl",
                         on_write=self.dirty.set)
        encoder = CpuEncoder(MODELS_DIR / ENCODER_RUN / "final", threads=CPU_CORES)
        escalator = LlmEscalator(encoder.labels, os.getenv("ESCALATION_MODEL", "qwen-sft"))
        self.api = create_app(encoder, escalator, log)

    def commit_loop(self) -> None:
        while True:
            self.dirty.wait()
            time.sleep(COMMIT_EVERY_S)
            self.dirty.clear()
            logs_volume.commit()

    @modal.exit()
    def stop(self) -> None:
        logs_volume.commit()

    @modal.asgi_app(requires_proxy_auth=True)
    def web(self):
        return self.api
