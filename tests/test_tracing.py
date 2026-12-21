import json

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from router.app import RequestLog, create_app
from router.policy import queue_for
from router.tracing import langfuse_auth_header, setup_tracing
from tests.test_router import SECRET, FakeEncoder, FakeLlm


def traced(tmp_path, enc=None, llm=None, **kw):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = create_app(enc or FakeEncoder(), llm or FakeLlm(), RequestLog(tmp_path / "log.jsonl"),
                     tracer=provider.get_tracer("test"), **kw)
    return TestClient(app), exporter


def by_name(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


def test_confident_encoder_has_route_encoder_and_decision_spans(tmp_path):
    c, ex = traced(tmp_path)
    body = c.post("/route", json={"id": "d1", "text": SECRET}).json()
    spans = by_name(ex)
    assert set(spans) == {"route", "encoder", "decision"}
    root = spans["route"]
    assert spans["encoder"].parent.span_id == root.context.span_id == spans["decision"].parent.span_id
    assert root.attributes["doc.id"] == "d1" and root.attributes["doc.chars"] == len(SECRET)
    assert len(root.attributes["doc.sha256"]) == 64
    assert root.attributes["router.decision"] == "route" and root.attributes["router.queue"] == queue_for("Email")
    assert body["trace_id"] == format(root.context.trace_id, "032x")


def test_escalation_adds_an_llm_span_with_genai_attributes(tmp_path):
    c, ex = traced(tmp_path, FakeEncoder(conf=0.5))
    c.post("/route", json={"text": SECRET})
    spans = by_name(ex)
    assert set(spans) == {"route", "encoder", "llm", "decision"}
    a = spans["llm"].attributes
    assert a["gen_ai.request.model"] == "qwen-sft" and a["gen_ai.operation.name"] == "chat"
    assert (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"]) == (700, 8)
    assert a["llm.label"] == "Loan Agreement" and a["llm.cost_usd"] > 0
    assert json.loads(a["langfuse.observation.cost_details"])["total"] == a["llm.cost_usd"]
    assert spans["decision"].attributes["router.decision"] == "route_llm"
    assert spans["llm"].parent.span_id == spans["route"].context.span_id


def test_failed_escalation_marks_the_llm_span_without_the_message(tmp_path):
    c, ex = traced(tmp_path, FakeEncoder(conf=0.5), FakeLlm(error=RuntimeError(f"echo: {SECRET}")))
    assert c.post("/route", json={"text": SECRET}).json()["decision"] == "abstain"
    llm = by_name(ex)["llm"]
    assert llm.status.status_code.name == "ERROR" and llm.status.description == "RuntimeError"
    assert llm.events == ()  # no exception event, whose message could carry the document


def test_request_timeout_marks_the_root_span(tmp_path):
    c, ex = traced(tmp_path, FakeEncoder(conf=0.5), FakeLlm(delay=1.0), llm_timeout_s=5, request_timeout_s=0.05)
    assert c.post("/route", json={"text": SECRET}).status_code == 504
    root = by_name(ex)["route"]
    assert root.status.description == "TimeoutError" and root.events == ()


@pytest.mark.parametrize("conf", [0.99, 0.5])
def test_no_span_holds_any_document_text(tmp_path, conf):
    c, ex = traced(tmp_path, FakeEncoder(conf=conf), FakeLlm(error=RuntimeError(SECRET)) if conf < 0.9 else None)
    c.post("/route", json={"id": "x", "text": SECRET})
    spans = ex.get_finished_spans()
    assert spans
    blob = json.dumps([[s.name, dict(s.attributes), s.status.description, [e.name for e in s.events]] for s in spans],
                      default=str)
    assert "078-05-1120" not in blob and "Jane" not in blob
    assert {s.attributes["langfuse.trace.name"] for s in spans} == {"route"}  # no "Unknown" in the dashboard
    allowed = ("doc.", "router.", "encoder.", "llm.", "gen_ai.", "langfuse.")
    assert all(k.startswith(allowed) for s in spans for k in s.attributes)


def test_tracing_is_a_noop_without_an_endpoint(tmp_path):
    tracer = setup_tracing({})
    with tracer.start_as_current_span("x") as sp:
        assert not sp.get_span_context().is_valid
    c = TestClient(create_app(FakeEncoder(), FakeLlm(), RequestLog(tmp_path / "log.jsonl")))
    body = c.post("/route", json={"text": SECRET}).json()
    assert len(body["trace_id"]) == 32  # a random id when no trace exists


def test_langfuse_auth_header_is_basic_auth_of_the_keys():
    import base64
    h = langfuse_auth_header("pk-lf-1", "sk-lf-2")
    assert base64.b64decode(h["Authorization"].removeprefix("Basic ")) == b"pk-lf-1:sk-lf-2"


def test_frameworks_own_telemetry_is_off(tmp_path):
    c, _ = traced(tmp_path)
    assert (c.app._telemetry["tracing"], c.app._telemetry["metrics"], c.app._telemetry["logs"]) == (False,) * 3
