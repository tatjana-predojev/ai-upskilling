"""The real models behind router/app.py: the encoder on CPU and the escalation LLM through LiteLLM."""
import json
import threading
import time
from pathlib import Path

import litellm

from router.app import Encoded, Escalated
from serving.client_classifier import MODELS, label_confidence, messages, response_format

MAX_LENGTH = 512  # the encoder's training length


class CpuEncoder:
    """The fine-tuned XLM-R on CPU, in fp32. One forward pass at a time, so concurrent requests queue
    instead of fighting over the cores. Confidence is temperature-scaled with the value fit on validation."""

    def __init__(self, model_dir: Path, threads: int | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        meta = json.loads((model_dir / "metadata.json").read_text())
        self.labels, self.temperature = meta["labels"], meta["temperature"]
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        assert [self.model.config.id2label[i] for i in range(len(self.labels))] == self.labels
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.lock = threading.Lock()
        self.predict("warmup")

    def predict(self, text: str) -> Encoded:
        import torch

        with self.lock:
            t0 = time.perf_counter()
            enc = self.tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            with torch.inference_mode():
                logits = self.model(**enc).logits[0].float()
            probs = torch.softmax(logits / self.temperature, dim=-1)
            seconds = time.perf_counter() - t0
        top = torch.topk(probs, 3)
        top3 = [(self.labels[i], float(p)) for p, i in zip(top.values, top.indices, strict=True)]
        return Encoded(top3[0][0], top3[0][1], top3, seconds)


class LlmEscalator:
    """`qwen-sft` (default) or `openai`, with the prompt, schema and confidence of the cached predictions."""

    def __init__(self, labels: list[str], name: str = "qwen-sft") -> None:
        self.name, self.labels = name, labels  # the label order of the cached predictions: sorted names

    async def predict(self, text: str) -> Escalated:
        r = await litellm.acompletion(
            **MODELS[self.name], messages=messages(text, self.labels), temperature=0, max_tokens=50,
            response_format=response_format(self.labels), logprobs=True, num_retries=1)
        content = r.choices[0].message.content
        label = json.loads(content)["label"]
        tokens = [(t.token, t.logprob) for t in r.choices[0].logprobs.content]
        confidence = label_confidence(content, label, tokens)
        if confidence is None:
            raise ValueError("logprobs do not match the answer")
        return Escalated(label, confidence, r.usage.prompt_tokens, r.usage.completion_tokens)
