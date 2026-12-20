"""The routing service: encoder first, an LLM when the encoder is unsure, a human when both are.

    uv run --group router uvicorn router.app:app          # real models, from models/encoder/final

`create_app` takes the two models as arguments so tests can pass fakes. The request log never holds
document text: only an id, a SHA-256 hash, the length and the predictions. Error fields hold exception
class names, because exception messages can echo the request.
"""
import asyncio
import hashlib
import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from router.cost import request_cost
from router.policy import ABSTAIN, ESCALATE, ROUTE_LLM, Decision, Pred, decide, queue_for

MAX_CHARS = 12_000  # the client's cut (serving/client_classifier.py); longer texts are truncated
LLM_TIMEOUT_S = 15.0
REQUEST_TIMEOUT_S = 30.0
REVIEW_QUEUE = "review"
LOG_FIELDS = ("ts", "id", "sha256", "chars", "encoder_label", "encoder_conf", "llm_label", "llm_conf",
              "decision", "label", "queue", "latency_ms", "cost_usd", "error")


@dataclass(frozen=True)
class Encoded:
    label: str
    confidence: float  # temperature-scaled
    top3: list[tuple[str, float]]
    cpu_s: float  # seconds the forward pass took


@dataclass(frozen=True)
class Escalated:
    label: str
    confidence: float  # label log-probability
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class EncoderModel(Protocol):
    def predict(self, text: str) -> Encoded: ...


class Escalator(Protocol):
    name: str

    async def predict(self, text: str) -> Escalated:
        """Raises if the call fails or its confidence cannot be computed."""


class RouteRequest(BaseModel):
    id: str | None = None
    text: str = Field(min_length=1)


class RequestLog:
    """Append-only JSONL, one line per request. `on_write` runs after each line (Modal commits the Volume)."""

    def __init__(self, path: Path, on_write: Callable[[], None] | None = None) -> None:
        self.path, self.on_write = path, on_write
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        assert set(record) == set(LOG_FIELDS), "log record fields changed"
        with self.lock, self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        if self.on_write:
            self.on_write()


def create_app(encoder: EncoderModel, escalator: Escalator, log: RequestLog,
               llm_timeout_s: float = LLM_TIMEOUT_S, request_timeout_s: float = REQUEST_TIMEOUT_S,
               t_encoder: float | None = None, t_llm: float | None = None,
               trust_agreement: bool | None = None) -> FastAPI:
    api = FastAPI(title="doc-router")
    knobs = {k: v for k, v in dict(t_encoder=t_encoder, t_llm=t_llm, trust_agreement=trust_agreement).items()
             if v is not None}

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "escalation_model": escalator.name}

    async def route_text(text: str) -> dict:
        """Runs the cascade on the (truncated) text. Fills `out` as it goes so a timeout keeps partial data."""
        enc = await run_in_threadpool(encoder.predict, text)
        out = dict(encoder=enc, llm=None, llm_error=None, models=["encoder"])
        first = decide(Pred(enc.label, enc.confidence), None, **knobs)
        out["decision"] = first
        if first.route == ESCALATE:
            out["models"].append(escalator.name)
            try:
                llm = await asyncio.wait_for(escalator.predict(text), llm_timeout_s)
                out["llm"] = llm
                out["decision"] = decide(Pred(enc.label, enc.confidence), Pred(llm.label, llm.confidence), **knobs)
            except Exception as e:  # never silently routed: a failed escalation goes to review
                out["llm_error"] = f"llm: {type(e).__name__}"
                out["decision"] = Decision(ABSTAIN, None)
        return out

    @api.post("/route")
    async def route(req: RouteRequest) -> dict:
        t0 = time.perf_counter()
        doc_id = req.id or uuid.uuid4().hex
        record = dict.fromkeys(LOG_FIELDS)
        record.update(ts=time.time(), id=doc_id, sha256=hashlib.sha256(req.text.encode()).hexdigest(),
                      chars=len(req.text))
        text = req.text[:MAX_CHARS]
        try:
            out = await asyncio.wait_for(route_text(text), request_timeout_s)
        except Exception as e:
            record.update(error=type(e).__name__, latency_ms=(time.perf_counter() - t0) * 1000)
            log.write(record)
            status = 504 if isinstance(e, TimeoutError) else 500
            raise HTTPException(status, f"routing failed: {type(e).__name__}") from None

        enc, llm, decision = out["encoder"], out["llm"], out["decision"]
        label = decision.label
        queue = queue_for(label) if label else REVIEW_QUEUE
        confidence = llm.confidence if decision.route == ROUTE_LLM else enc.confidence
        cost = request_cost(enc.cpu_s, escalator.name if llm else None,
                            llm.prompt_tokens if llm else None, llm.completion_tokens if llm else None)
        latency_ms = (time.perf_counter() - t0) * 1000
        record.update(encoder_label=enc.label, encoder_conf=enc.confidence,
                      llm_label=llm.label if llm else None, llm_conf=llm.confidence if llm else None,
                      decision=decision.route, label=label, queue=queue, latency_ms=latency_ms,
                      cost_usd=cost, error=out["llm_error"])
        log.write(record)
        return dict(label=label, queue=queue, confidence=confidence, decision=decision.route,
                    models_used=out["models"], latency_ms=latency_ms, cost_usd=cost,
                    trace_id=uuid.uuid4().hex)  # Step 3 replaces this with the OpenTelemetry trace id

    return api


def default_app() -> FastAPI:
    """Real models on the laptop: `uvicorn router.app:default_app --factory`."""
    from router.models import CpuEncoder, LlmEscalator

    model_dir = Path(os.getenv("ENCODER_DIR", "models/encoder/final"))
    encoder = CpuEncoder(model_dir)
    return create_app(encoder, LlmEscalator(encoder.labels, os.getenv("ESCALATION_MODEL", "qwen-sft")),
                      RequestLog(Path(os.getenv("REQUEST_LOG", "logs/requests.jsonl"))))
