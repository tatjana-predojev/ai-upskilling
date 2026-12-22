"""The routing service: encoder first, an LLM when the encoder is unsure, a human when both are.

    uv run --group router uvicorn router.app:app          # real models, from models/encoder/final

`create_app` takes the two models as arguments so tests can pass fakes. The request log never holds
document text: only an id, a SHA-256 hash, the length and the predictions. Error fields hold exception
class names, because exception messages can echo the request. The one exception is the optional review
queue (`router/review.py`, local SQLite), which keeps the text of documents that need a human.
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
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode, Tracer
from pydantic import BaseModel, Field

from router.cost import llm_cost, request_cost
from router.guardrails import apply_guards, scan
from router.policy import ABSTAIN, ESCALATE, ROUTE_LLM, Decision, Pred, decide, queue_for
from router.review import ReviewQueue, review_reason

MAX_CHARS = 12_000  # the client's cut (serving/client_classifier.py); longer texts are truncated
LLM_TIMEOUT_S = 15.0
REQUEST_TIMEOUT_S = 30.0
REVIEW_QUEUE = "review"
LOG_FIELDS = ("ts", "id", "sha256", "chars", "encoder_label", "encoder_conf", "llm_label", "llm_conf",
              "decision", "label", "queue", "latency_ms", "cost_usd", "error", "flags", "guard")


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


TRACE_NAME = "route"


def span(tracer: Tracer, name: str, **attributes):
    """A span that never records exception messages: they can echo the request, and so the document.

    Every span carries the trace name: Langfuse v4 counts spans, and one without it shows as "Unknown".
    """
    return tracer.start_as_current_span(name, attributes={"langfuse.trace.name": TRACE_NAME, **attributes},
                                        record_exception=False, set_status_on_exception=False)


def fail(sp: Span, e: BaseException) -> None:
    sp.set_status(Status(StatusCode.ERROR, type(e).__name__))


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
               trust_agreement: bool | None = None, tracer: Tracer | None = None,
               review: ReviewQueue | None = None, guardrails: bool = True) -> FastAPI:
    tracer = tracer or trace.get_tracer("doc-router")  # a no-op tracer unless router.tracing installed an exporter
    # FastAPI 0.168 emits its own spans once a global tracer provider exists. Switched off, so the only spans
    # are the ones below, each reviewed for privacy, and `route` is the root of the trace.
    api = FastAPI(title="doc-router", telemetry={"tracing": False, "metrics": False, "logs": False})
    knobs = {k: v for k, v in dict(t_encoder=t_encoder, t_llm=t_llm, trust_agreement=trust_agreement).items()
             if v is not None}

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "escalation_model": escalator.name}

    async def route_text(text: str) -> dict:
        """Runs the cascade on the (truncated) text, as the child spans encoder, llm and decision."""
        with span(tracer, "encoder") as sp:
            try:
                enc = await run_in_threadpool(encoder.predict, text)
            except Exception as e:
                fail(sp, e)
                raise
            sp.set_attributes({"encoder.label": enc.label, "encoder.confidence": enc.confidence,
                               "encoder.cpu_s": enc.cpu_s})
        enc_pred = Pred(enc.label, enc.confidence)
        flags = scan(text) if guardrails else []  # on the text the models see (already truncated)
        out = dict(encoder=enc, llm=None, llm_error=None, models=["encoder"], flags=flags, guard=None)
        first = decide(enc_pred, None, **knobs)
        if first.route == ESCALATE:
            out["models"].append(escalator.name)
            with span(tracer, "llm", **{"gen_ai.operation.name": "chat", "gen_ai.request.model": escalator.name,
                                        "gen_ai.request.temperature": 0.0, "gen_ai.request.max_tokens": 50,
                                        "langfuse.observation.type": "generation"}) as sp:
                try:
                    llm = await asyncio.wait_for(escalator.predict(text), llm_timeout_s)
                    out["llm"] = llm
                    cost = llm_cost(escalator.name, llm.prompt_tokens, llm.completion_tokens)
                    sp.set_attributes({"gen_ai.usage.input_tokens": llm.prompt_tokens or 0,
                                       "gen_ai.usage.output_tokens": llm.completion_tokens or 0,
                                       "llm.label": llm.label, "llm.confidence": llm.confidence,
                                       "llm.cost_usd": cost,
                                       "langfuse.observation.cost_details": json.dumps({"total": cost})})
                except Exception as e:  # never silently routed: a failed escalation goes to review
                    fail(sp, e)
                    out["llm_error"] = f"llm: {type(e).__name__}"
        with span(tracer, "decision") as sp:
            if first.route != ESCALATE:
                decision = first
            elif out["llm"] is None:
                decision = Decision(ABSTAIN, None)
            else:
                decision = decide(enc_pred, Pred(out["llm"].label, out["llm"].confidence), **knobs)
                if guardrails:
                    guarded = apply_guards(decision, enc.label, [label for label, _ in enc.top3], out["llm"].label, flags)
                    decision, out["guard"] = guarded.decision, guarded.guard
            out["decision"] = decision
            out["queue"] = queue_for(decision.label) if decision.label else REVIEW_QUEUE
            sp.set_attributes({"router.decision": decision.route, "router.queue": out["queue"],
                               "router.label": decision.label or "", "router.flags": ",".join(flags),
                               "router.guard": out["guard"] or ""})
        return out

    @api.post("/route")
    async def route(req: RouteRequest) -> dict:
        t0 = time.perf_counter()
        doc_id = req.id or uuid.uuid4().hex
        digest = hashlib.sha256(req.text.encode()).hexdigest()
        record = dict.fromkeys(LOG_FIELDS)
        record.update(ts=time.time(), id=doc_id, sha256=digest, chars=len(req.text))
        text = req.text[:MAX_CHARS]
        with span(tracer, "route", **{"doc.id": doc_id, "doc.sha256": digest, "doc.chars": len(req.text)}) as root:
            ctx = root.get_span_context()
            trace_id = format(ctx.trace_id, "032x") if ctx.is_valid else uuid.uuid4().hex
            try:
                out = await asyncio.wait_for(route_text(text), request_timeout_s)
            except Exception as e:
                fail(root, e)
                record.update(error=type(e).__name__, latency_ms=(time.perf_counter() - t0) * 1000)
                log.write(record)
                status = 504 if isinstance(e, TimeoutError) else 500
                raise HTTPException(status, f"routing failed: {type(e).__name__}") from None

            enc, llm, decision, queue = out["encoder"], out["llm"], out["decision"], out["queue"]
            label = decision.label
            confidence = llm.confidence if decision.route == ROUTE_LLM else enc.confidence
            cost = request_cost(enc.cpu_s, escalator.name if llm else None,
                                llm.prompt_tokens if llm else None, llm.completion_tokens if llm else None)
            latency_ms = (time.perf_counter() - t0) * 1000
            root.set_attributes({"router.decision": decision.route, "router.queue": queue,
                                 "router.confidence": confidence, "router.cost_usd": cost,
                                 "router.escalated": llm is not None or out["llm_error"] is not None})
            reason = review_reason(decision.route, enc.label, llm.label if llm else None)
            root.set_attribute("router.review_queued", reason is not None and review is not None)
            if reason and review is not None:  # the queue is the only place the text is stored
                try:
                    await run_in_threadpool(
                        review.add, request_id=doc_id, sha256=digest, reason=reason, decision=decision.route,
                        encoder_label=enc.label, encoder_conf=enc.confidence, llm_label=llm.label if llm else None,
                        llm_conf=llm.confidence if llm else None, text=req.text, ts=record["ts"])
                except Exception as e:  # routing still succeeds; the failure shows in the log (class name only)
                    fail(root, e)
                    out["llm_error"] = "; ".join(filter(None, [out["llm_error"], f"review: {type(e).__name__}"]))
        record.update(encoder_label=enc.label, encoder_conf=enc.confidence,
                      llm_label=llm.label if llm else None, llm_conf=llm.confidence if llm else None,
                      decision=decision.route, label=label, queue=queue, latency_ms=latency_ms,
                      cost_usd=cost, error=out["llm_error"], flags=",".join(out["flags"]) or None, guard=out["guard"])
        log.write(record)
        return dict(label=label, queue=queue, confidence=confidence, decision=decision.route,
                    models_used=out["models"], latency_ms=latency_ms, cost_usd=cost, trace_id=trace_id)

    return api


def default_app() -> FastAPI:
    """Real models on the laptop: `uvicorn router.app:default_app --factory`."""
    from router.models import CpuEncoder, LlmEscalator
    from router.tracing import setup_tracing

    model_dir = Path(os.getenv("ENCODER_DIR", "models/encoder/final"))
    encoder = CpuEncoder(model_dir)
    return create_app(encoder, LlmEscalator(encoder.labels, os.getenv("ESCALATION_MODEL", "qwen-sft")),
                      RequestLog(Path(os.getenv("REQUEST_LOG", "logs/requests.jsonl"))), tracer=setup_tracing(),
                      review=ReviewQueue(Path(os.getenv("REVIEW_DB", "review/queue.sqlite"))))
