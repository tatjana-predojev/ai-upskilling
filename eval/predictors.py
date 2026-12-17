"""One interface for every classifier: predict(texts) -> one Prediction per text."""

import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib
import litellm
import modal

from eval.classical import MODEL_DIR
from serving.client_classifier import (MODELS, is_self_hosted, messages, response_format,
                                       wait_until_healthy)


@dataclass
class Prediction:
    label: str | None
    confidence: float | None
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    started_at: float | None = None  # epoch seconds; cost_analysis.py derives wall time from it
    error: str | None = None
    gpu_s: float | None = None  # encoder only: this document's share of the batched L4 time
    confidence_calibrated: float | None = None  # encoder only: temperature-scaled on validation data


class Predictor(Protocol):
    name: str

    def predict(self, texts: list[str]) -> list[Prediction]: ...


class ClassicalPredictor:
    """A saved TF-IDF model. Predicts one document at a time, so latency is per document."""

    def __init__(self, name: str, model_dir: Path = MODEL_DIR) -> None:
        self.name = name
        try:
            self.vectorizer = joblib.load(model_dir / "tfidf.joblib")
            self.model = joblib.load(model_dir / f"{name}.joblib")
            self.classes = joblib.load(model_dir / "classes.joblib")
            if name == "lgbm":
                self.model.set_params(n_jobs=1)  # one core, which is what the cost estimate assumes
        except FileNotFoundError as e:
            raise SystemExit(f"{e.filename} not found: run `uv run eval/classical.py` first") from e

    def predict(self, texts: list[str]) -> list[Prediction]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> Prediction:
        started_at = time.time()
        t0 = time.perf_counter()
        probs = self.model.predict_proba(self.vectorizer.transform([text]))[0]
        latency_s = time.perf_counter() - t0
        best = probs.argmax()
        return Prediction(str(self.classes[self.model.classes_[best]]), float(probs[best]), latency_s,
                          started_at=started_at)


def label_confidence(content: str, label: str, tokens: list[tuple[str, float]]) -> float | None:
    """exp(sum of log-probabilities of the tokens that overlap the label value).

    content is the model's JSON answer and tokens its (text, logprob) pairs. Tokens may continue past
    the answer (vLLM includes the end-of-turn token). None if they don't match.
    """
    if not "".join(t for t, _ in tokens).startswith(content):
        return None
    value = json.dumps(label, ensure_ascii=False)[1:-1]
    start = content.find(value, content.find('"label"') + len('"label"'))
    if start < 0:
        return None
    end = start + len(value)
    total, pos = 0.0, 0
    for text, logprob in tokens:
        if pos < end and pos + len(text) > start:
            total += logprob
        pos += len(text)
    return min(1.0, math.exp(total))


class LLMPredictor:
    """qwen or a qwen-* adapter (Modal endpoint) or openai, with the prompt and schema of serving/client_classifier.py."""

    def __init__(self, name: str, labels: list[str], concurrency: int = 32) -> None:
        self.name = name
        self.labels = labels
        self.concurrency = concurrency

    def predict(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            return []
        if is_self_hosted(self.name):
            print(f"{self.name}: server healthy after {wait_until_healthy():.0f}s", flush=True)
        return asyncio.run(self._predict_all(texts))

    async def _predict_all(self, texts: list[str]) -> list[Prediction]:
        sem = asyncio.Semaphore(self.concurrency)

        async def one(text: str) -> Prediction:
            async with sem:
                return await self._one(text)

        await self._one(texts[0])  # untimed warmup
        return list(await asyncio.gather(*(one(t) for t in texts)))

    async def _one(self, text: str) -> Prediction:
        started_at = time.time()
        t0 = time.perf_counter()
        try:
            r = await litellm.acompletion(
                **MODELS[self.name], messages=messages(text, self.labels), temperature=0,
                max_tokens=50, response_format=response_format(self.labels), logprobs=True,
                num_retries=3,
            )
            latency_s = time.perf_counter() - t0
            content = r.choices[0].message.content
            label = json.loads(content)["label"]
            tokens = [(t.token, t.logprob) for t in r.choices[0].logprobs.content]
            confidence = label_confidence(content, label, tokens)
            error = None
            if confidence is None:
                error = f"logprobs {''.join(t for t, _ in tokens)!r} do not match answer {content!r}"
            return Prediction(label, confidence, latency_s, r.usage.prompt_tokens,
                              r.usage.completion_tokens, started_at, error)
        except Exception as e:
            return Prediction(None, None, time.perf_counter() - t0, started_at=started_at,
                              error=f"{type(e).__name__}: {e}")


class EncoderPredictor:
    """The fine-tuned encoder on the warm Modal container (`uv run modal deploy training/encoder_serve.py`).

    Two timed passes over the same documents, after an untimed warmup:
    - batches of 32: label, confidence and `gpu_s`, the L4 seconds that cost is computed from;
    - one document per call, sequentially: `latency_s`, measured from here, so it includes the network
      like the LLMs' latency does (they run 32 requests at once, this runs one).
    """

    name = "encoder"

    def __init__(self, run: str = "encoder", batch_size: int = 32) -> None:
        self.run, self.batch_size = run, batch_size
        try:
            self.remote = modal.Cls.from_name("doc-router-encoder", "Encoder")()
            self.remote.predict.remote(["warmup"], 1, run)
        except modal.exception.NotFoundError as e:
            raise SystemExit("the encoder app is not deployed: run "
                             "`uv run modal deploy training/encoder_serve.py`") from e

    def predict(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            return []
        batched = self.remote.predict.remote(texts, self.batch_size, self.run)
        out = []
        for text, b in zip(texts, batched, strict=True):
            started_at = time.time()
            t0 = time.perf_counter()
            self.remote.predict.remote([text], 1, self.run)
            out.append(Prediction(b["label"], b["confidence"], time.perf_counter() - t0,
                                  started_at=started_at, gpu_s=b["seconds"] / b["batch_len"],
                                  confidence_calibrated=b["confidence_calibrated"]))
        return out
