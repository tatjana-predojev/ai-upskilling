import json

import pytest
from fastapi.testclient import TestClient

from router.app import LOG_FIELDS, MAX_CHARS, Encoded, Escalated, RequestLog, create_app
from router.policy import queue_for

SECRET = "SSN 078-05-1120 Jane Doe"


class FakeEncoder:
    def __init__(self, label="Email", conf=0.99, top3=None):
        self.label, self.conf, self.seen = label, conf, []
        # by default the fake LLM's usual answer is the encoder's second choice
        self.top3 = top3 or [(label, conf), ("Loan Agreement", 0.2), ("Invoice", 0.1)]

    def predict(self, text):
        self.seen.append(text)
        return Encoded(self.label, self.conf, self.top3, 0.2)


class FakeLlm:
    name = "qwen-sft"

    def __init__(self, label="Loan Agreement", conf=0.95, error=None, delay=0.0):
        self.label, self.conf, self.error, self.delay, self.calls = label, conf, error, delay, 0

    async def predict(self, text):
        import asyncio
        self.calls += 1
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return Escalated(self.label, self.conf, 700, 8)


def make(tmp_path, enc=None, llm=None, **kw):
    log = RequestLog(tmp_path / "requests.jsonl")
    enc, llm = enc or FakeEncoder(), llm or FakeLlm()
    return TestClient(create_app(enc, llm, log, **kw)), enc, llm, log


def records(log):
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def test_confident_encoder_routes_without_the_llm(tmp_path):
    c, _, llm, log = make(tmp_path)
    r = c.post("/route", json={"id": "a", "text": SECRET}).json()
    assert (r["decision"], r["label"], r["models_used"]) == ("route", "Email", ["encoder"])
    assert r["queue"] == queue_for("Email") and llm.calls == 0
    assert set(r) == {"label", "queue", "confidence", "decision", "models_used", "latency_ms", "cost_usd", "trace_id"}


def test_unsure_encoder_escalates_and_trusts_a_confident_llm(tmp_path):
    c, _, llm, log = make(tmp_path, FakeEncoder(conf=0.5))
    r = c.post("/route", json={"text": SECRET}).json()
    assert (r["decision"], r["label"], r["confidence"]) == ("route_llm", "Loan Agreement", 0.95)
    assert r["models_used"] == ["encoder", "qwen-sft"] and r["queue"] == queue_for("Loan Agreement")
    assert r["cost_usd"] > 0
    rec = records(log)[0]
    assert (rec["llm_label"], rec["encoder_label"], rec["decision"]) == ("Loan Agreement", "Email", "route_llm")


def test_two_unsure_models_abstain(tmp_path):
    c, *_ = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(conf=0.4))
    r = c.post("/route", json={"text": SECRET}).json()
    assert (r["decision"], r["label"], r["queue"]) == ("abstain", None, "review")


@pytest.mark.parametrize("error", [RuntimeError(f"upstream echoed: {SECRET}"), ConnectionError("down")])
def test_llm_failure_goes_to_review_and_logs_no_message(tmp_path, error):
    c, _, _, log = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(error=error))
    r = c.post("/route", json={"text": SECRET})
    assert r.status_code == 200 and r.json()["decision"] == "abstain"
    rec = records(log)[0]
    assert rec["error"] == f"llm: {type(error).__name__}" and SECRET not in log.path.read_text()


def test_llm_timeout_goes_to_review(tmp_path):
    c, *_ = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(delay=1.0), llm_timeout_s=0.05)
    r = c.post("/route", json={"text": SECRET}).json()
    assert r["decision"] == "abstain"


def test_request_timeout_is_a_504_and_is_logged(tmp_path):
    c, _, _, log = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(delay=1.0), llm_timeout_s=5, request_timeout_s=0.05)
    assert c.post("/route", json={"text": SECRET}).status_code == 504
    assert records(log)[0]["error"] == "TimeoutError"


def test_long_text_is_truncated_not_rejected(tmp_path):
    c, enc, _, log = make(tmp_path)
    assert c.post("/route", json={"text": "x" * (MAX_CHARS + 500)}).status_code == 200
    assert len(enc.seen[0]) == MAX_CHARS and records(log)[0]["chars"] == MAX_CHARS + 500


def test_empty_text_is_rejected(tmp_path):
    c, *_ = make(tmp_path)
    assert c.post("/route", json={"text": ""}).status_code == 422


def test_log_has_exactly_the_spec_fields_and_no_text(tmp_path):
    c, _, _, log = make(tmp_path, FakeEncoder(conf=0.5))
    c.post("/route", json={"id": "doc-1", "text": SECRET})
    c.post("/route", json={"id": "doc-2", "text": SECRET + " again"})
    raw = log.path.read_text()
    recs = records(log)
    assert len(recs) == 2 and all(tuple(r) == LOG_FIELDS for r in recs)
    assert recs[0]["id"] == "doc-1" and len(recs[0]["sha256"]) == 64 and recs[0]["chars"] == len(SECRET)
    assert "078-05-1120" not in raw and "Jane" not in raw


def test_health(tmp_path):
    c, *_ = make(tmp_path)
    assert c.get("/health").json() == {"status": "ok", "escalation_model": "qwen-sft"}


def test_cost_constants_match_the_deployed_container():
    from router.serve_modal import CPU_CORES, MEMORY_MIB
    from serving.cost_analysis import ROUTER_CPU_CORES, ROUTER_MEM_GIB

    assert (CPU_CORES, MEMORY_MIB / 1024) == (ROUTER_CPU_CORES, ROUTER_MEM_GIB)
