import json

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from review.cli import export, feedback_record, row_of, simulate, simulated_label
from router.app import MAX_CHARS, RequestLog, create_app
from router.policy import queue_for
from router.review import LABELLED, OPEN, ReviewQueue, review_reason
from tests.test_router import SECRET, FakeEncoder, FakeLlm


def make(tmp_path, enc=None, llm=None, queue=True):
    q = ReviewQueue(tmp_path / "queue.sqlite") if queue is True else queue
    log = RequestLog(tmp_path / "log.jsonl")
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = create_app(enc or FakeEncoder(), llm or FakeLlm(), log, review=q, tracer=provider.get_tracer("t"))
    return TestClient(app), q, log, exporter


def item(**kw):
    base = dict(request_id="baseline-1", sha256="a" * 64, reason="abstain", decision="abstain",
                encoder_label="Email", encoder_conf=0.5, llm_label=None, llm_conf=None, text="some text")
    return {**base, **kw}


def test_review_reason():
    assert review_reason("route", "Email", None) is None
    assert review_reason("abstain", "Email", None) == "abstain"
    assert review_reason("abstain", "Email", "Loan Agreement") == "abstain"
    assert review_reason("route_llm", "Email", "Loan Agreement") == "disagree"
    assert review_reason("route_llm", "Email", "Email") is None  # the LLM agrees: nothing to review


def test_abstain_is_queued_with_the_full_text(tmp_path):
    long = SECRET + "x" * (MAX_CHARS + 500)
    c, q, _, _ = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(conf=0.4))
    assert c.post("/route", json={"id": "a", "text": long}).json()["decision"] == "abstain"
    [row] = q.items(with_text=True)
    assert (row["reason"], row["decision"], row["status"], row["chars"]) == ("abstain", "abstain", OPEN, len(long))
    assert row["text"] == long and row["encoder_label"] == "Email" and row["llm_label"] == "Loan Agreement"


def test_llm_disagreement_is_queued_and_agreement_is_not(tmp_path):
    c, q, _, _ = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(label="Loan Agreement", conf=0.95))
    assert c.post("/route", json={"id": "a", "text": "one"}).json()["decision"] == "route_llm"
    assert [r["reason"] for r in q.items()] == ["disagree"]
    c2, q2, _, _ = make(tmp_path / "x", FakeEncoder(label="Email", conf=0.5), FakeLlm(label="Email", conf=0.95))
    assert c2.post("/route", json={"id": "a", "text": "one"}).json()["decision"] == "route_llm"
    assert q2.items() == []


def test_a_confident_encoder_is_not_queued_and_a_failed_llm_is(tmp_path):
    c, q, _, _ = make(tmp_path)
    c.post("/route", json={"text": "one"})
    assert q.items() == []
    c, q, log, _ = make(tmp_path / "y", FakeEncoder(conf=0.5), FakeLlm(error=RuntimeError("boom")))
    assert c.post("/route", json={"id": "f", "text": "two"}).json()["decision"] == "abstain"
    assert [r["reason"] for r in q.items()] == ["abstain"]


def test_the_same_text_is_queued_once(tmp_path):
    c, q, _, _ = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(conf=0.4))
    for i in range(3):
        c.post("/route", json={"id": f"r{i}", "text": SECRET})
    assert len(q.items()) == 1


def test_no_queue_configured_changes_nothing(tmp_path):
    c, _, log, _ = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(conf=0.4), queue=None)
    assert c.post("/route", json={"text": SECRET}).json()["decision"] == "abstain"


def test_a_failing_queue_does_not_break_routing(tmp_path):
    class Broken(ReviewQueue):
        def add(self, **kw):
            raise OSError(f"disk full while saving {kw['text']}")  # the message echoes the document

    c, _, log, ex = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(conf=0.4), queue=Broken(tmp_path / "q.sqlite"))
    r = c.post("/route", json={"id": "z", "text": SECRET})
    assert r.status_code == 200 and r.json()["decision"] == "abstain"
    rec = json.loads(log.path.read_text())
    assert rec["error"] == "review: OSError"
    assert SECRET not in log.path.read_text() and SECRET not in repr([s.attributes for s in ex.get_finished_spans()])
    assert not any(s.events for s in ex.get_finished_spans())


def test_the_queue_is_the_only_place_the_text_is_stored(tmp_path):
    c, q, log, ex = make(tmp_path, FakeEncoder(conf=0.5), FakeLlm(conf=0.4))
    body = c.post("/route", json={"id": "p", "text": SECRET}).text
    assert SECRET in q.items(with_text=True)[0]["text"]
    assert SECRET not in body and SECRET not in log.path.read_text()
    spans = ex.get_finished_spans()
    assert SECRET not in repr([(s.name, dict(s.attributes), s.events) for s in spans])
    root = next(s for s in spans if s.name == "route")
    assert root.attributes["router.review_queued"] is True
    assert not any("text" in key for s in spans for key in s.attributes)


def test_labelling_and_stats(tmp_path):
    q = ReviewQueue(tmp_path / "q.sqlite")
    q.add(**item(request_id="a", sha256="1" * 64))
    q.add(**item(request_id="b", sha256="2" * 64, reason="disagree", decision="route_llm", llm_label="Loan Agreement",
                 llm_conf=0.95, encoder_label="Loan Agreement"))
    first = q.items()[0]["id"]
    q.label(first, "Email", "human")
    assert q.get(first)["status"] == LABELLED and q.get(first)["human_label"] == "Email"
    s = q.stats()
    assert (s["total"], s["open"], s["labelled"]) == (2, 1, 1)
    assert s["by_decision"] == {"abstain": 1, "route_llm": 1} and s["by_reason"] == {"abstain": 1, "disagree": 1}
    assert s["by_queue"] == {queue_for("Email"): 1, queue_for("Loan Agreement"): 1}
    assert s["by_labeller"] == {"human": 1}


def test_label_rejects_unknown_types_and_items(tmp_path):
    q = ReviewQueue(tmp_path / "q.sqlite")
    q.add(**item())
    with pytest.raises(ValueError):
        q.label(1, "Not A Type", "human")
    with pytest.raises(ValueError):
        q.label(99, "Email", "human")
    assert q.get(1)["status"] == OPEN


def test_list_hides_the_text_unless_asked(tmp_path):
    q = ReviewQueue(tmp_path / "q.sqlite")
    q.add(**item(text=SECRET))
    assert "text" not in q.items()[0] and q.items(with_text=True)[0]["text"] == SECRET


def test_export_is_read_back_in_the_training_format(tmp_path):
    q = ReviewQueue(tmp_path / "q.sqlite")
    q.add(**item(request_id="a", sha256="1" * 64, text="doc one"))
    q.add(**item(request_id="b", sha256="2" * 64, text="doc two"))
    q.label(1, "Email", "simulated")  # item 2 stays open and is not exported
    out = tmp_path / "feedback_v1.jsonl"
    assert export(q, out) == 1
    [rec] = [json.loads(line) for line in out.read_text().splitlines()]
    assert rec["generated_text"] == "doc one" and rec["document_type"] == "Email"
    assert set(rec) == {"generated_text", "document_type", "request_id", "sha256", "reason", "labelled_by"}
    assert rec["labelled_by"] == "simulated" and queue_for(rec["document_type"])
    assert rec == feedback_record(q.get(1))
    with pytest.raises(SystemExit):
        export(q, out)  # a feedback set is versioned: no silent overwrite
    assert export(q, out, force=True) == 1


class FakeTest(list):
    pass


def test_simulated_label_uses_the_row_in_the_id_and_checks_the_text():
    import hashlib
    test = FakeTest([dict(generated_text="doc zero", document_type="Email"),
                     dict(generated_text="doc one", document_type="Loan Agreement")])
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
    assert simulated_label(dict(request_id="baseline-1", sha256=sha("doc one")), test) == "Loan Agreement"
    assert simulated_label(dict(request_id="1", sha256=sha("doc one")), test) == "Loan Agreement"
    assert simulated_label(dict(request_id="baseline-1", sha256=sha("other")), test) is None  # wrong text
    assert simulated_label(dict(request_id="noisy-0", sha256=sha("garbled doc")), test) == "Email"  # corrupted copy
    assert simulated_label(dict(request_id="baseline-7", sha256=sha("x")), test) is None  # no such row
    assert simulated_label(dict(request_id="abc", sha256=sha("x")), test) is None


def test_row_of():
    assert row_of("class_shift-123") == ("class_shift", 123) and row_of("45") == ("", 45)
    assert row_of("a1b2c3") is None and row_of("trace-xyz") is None


def test_simulate_labels_open_items_through_the_queue(tmp_path):
    import hashlib
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
    test = FakeTest([dict(generated_text="doc zero", document_type="Email"),
                     dict(generated_text="doc one", document_type="Loan Agreement")])
    q = ReviewQueue(tmp_path / "q.sqlite")
    q.add(**item(request_id="baseline-0", sha256=sha("doc zero"), text="doc zero"))
    q.add(**item(request_id="noisy-1", sha256=sha("d0c one"), text="d0c one"))
    q.add(**item(request_id="baseline-1", sha256=sha("tampered"), text="tampered"))  # text is not the row's
    assert simulate(q, test) == (2, 1)
    assert [(r["request_id"], r["human_label"], r["labelled_by"]) for r in q.items(status=LABELLED)] == [
        ("baseline-0", "Email", "simulated"), ("noisy-1", "Loan Agreement", "simulated")]
    assert [r["request_id"] for r in q.items(status=OPEN)] == ["baseline-1"]
    out = tmp_path / "f.jsonl"
    assert export(q, out) == 2 and len(out.read_text().splitlines()) == 2
