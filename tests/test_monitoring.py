import json
import random

import pytest

from monitoring.metrics import CONF_EDGES, evaluate, psi, shares, window_metrics
from monitoring.replay import corrupt, plan_scenarios
from monitoring.report import END, START, windows, write_report

RULES = json.loads(open("monitoring/alerts.json").read())
QUEUE = {"A": "q1", "B": "q1", "C": "q2", "D": "q2"}.get


def rec(rid="baseline-1", label="A", conf=0.99, decision="route", latency=100.0, cost=1e-5):
    return dict(id=rid, encoder_label=label, encoder_conf=conf, decision=decision, latency_ms=latency, cost_usd=cost)


def test_psi_is_zero_for_the_same_mix_and_grows_with_the_shift():
    ref = {"a": 50, "b": 50}
    assert psi(ref, {"a": 5, "b": 5}) == pytest.approx(0)
    assert psi(ref, {"a": 60, "b": 40}) < 0.1 < 0.2 < psi(ref, {"a": 90, "b": 10})


def test_psi_handles_a_class_missing_on_one_side():
    assert psi({"a": 10, "b": 10}, {"a": 10, "c": 10}) > 0.2


def test_psi_needs_documents():
    with pytest.raises(ValueError):
        psi({"a": 1}, {})


def test_psi_noise_on_queues_stays_below_the_alert_for_an_unshifted_sample():
    rng = random.Random(0)
    queues = list("abcdefghi")
    weights = [980, 776, 690, 423, 415, 403, 391, 119, 94]
    ref = {q: w for q, w in zip(queues, weights, strict=True)}
    for _ in range(20):
        sample = [rng.choices(queues, weights)[0] for _ in range(500)]
        assert psi(ref, {q: sample.count(q) for q in queues}) < RULES["psi_queue_max"]


def test_psi_class_threshold_is_above_the_noise_of_an_unshifted_window():
    expected_noise = (60 - 1) * (1 / 500 + 1 / 1000)  # the formula in psi(), for the replay's sizes
    assert RULES["psi_class_max"] >= 0.2 + expected_noise - 0.02


def test_shares_cover_the_closing_edge_and_sum_to_one():
    s = shares([0.1, 0.6, 0.97, 1.0], CONF_EDGES)
    assert sum(s) == pytest.approx(1)
    assert s[-1] == pytest.approx(0.25) and s[-2] == pytest.approx(0.25)  # 1.0 is in the last bin, 0.97 before it


def test_window_metrics():
    recs = [rec(label="A", conf=1.0), rec(label="C", conf=0.5, decision="abstain", latency=900.0),
            rec(label="D", conf=0.7, decision="route_llm", cost=3e-5),
            dict(rec(label=None, conf=None), encoder_label=None, encoder_conf=None, latency_ms=30000.0)]
    m = window_metrics(recs, {"A": 5, "B": 5, "C": 5, "D": 5}, QUEUE)
    assert (m["n"], m["errors"]) == (4, 1)
    assert m["mean_confidence"] == pytest.approx(0.7333, abs=1e-3)
    assert m["escalation_rate"] == pytest.approx(2 / 3) and m["abstain_rate"] == pytest.approx(1 / 3)
    assert m["usd_per_1k"] == pytest.approx(1e3 * (1e-5 + 1e-5 + 3e-5) / 3)
    assert m["p95_ms"] < 900.0 and m["psi_queue"] >= 0


def test_window_metrics_rejects_an_empty_window():
    with pytest.raises(ValueError):
        window_metrics([dict(rec(), encoder_label=None)], {"A": 1}, QUEUE)


def base(abstain=0.02, conf=0.95):
    return dict(psi_queue=0.0, psi_class=0.0, abstain_rate=abstain, mean_confidence=conf)


def test_evaluate_baseline_against_itself_raises_nothing():
    assert evaluate(base(), base(), RULES) == []


def test_evaluate_each_alert_alone():
    assert evaluate(dict(base(), psi_queue=0.21), base(), RULES) == ["psi_queue"]
    assert evaluate(dict(base(), psi_class=0.41), base(), RULES) == ["psi_class"]
    assert evaluate(dict(base(), abstain_rate=0.05), base(), RULES) == ["abstention"]
    assert evaluate(dict(base(), mean_confidence=0.89), base(), RULES) == ["confidence"]
    assert evaluate(dict(base(), psi_queue=0.2, psi_class=0.4, mean_confidence=0.9, abstain_rate=0.04), base(), RULES) == []  # at the limits


def test_evaluate_abstention_floor():
    # a baseline with no abstentions would make any abstention an alert; the floor sets the limit at 2%
    assert evaluate(dict(base(), abstain_rate=0.015), base(abstain=0.0), RULES) == []
    assert evaluate(dict(base(), abstain_rate=0.03), base(abstain=0.0), RULES) == ["abstention"]


def pool():
    rows, row = [], 0
    for label, n in {"A": 60, "B": 40, "C": 80, "D": 30}.items():
        for i in range(n):
            rows.append(dict(row=row, label=label, language="German" if i % 4 == 0 else "English"))
            row += 1
    return rows


def test_plan_is_disjoint_and_sized():
    p = plan_scenarios(pool(), 20, "German", queue_of=QUEUE)
    assert set(p) == {"baseline", "class_shift", "language_shift", "noisy"}
    rows = [r for v in p.values() for r in v]
    assert len(rows) == len(set(rows))
    assert all(len(p[s]) == 20 for s in ("baseline", "class_shift", "noisy"))
    assert len(p["language_shift"]) == 20
    assert plan_scenarios(pool(), 20, "German", queue_of=QUEUE) == p  # seeded


def test_plan_class_shift_takes_half_of_the_traffic_from_five_classes():
    big = [dict(row=r, label=f"L{r % 12}", language="English") for r in range(1200)]  # 12 labels, one queue each
    p = plan_scenarios(big, 40, "English", queue_of=lambda label: label)
    by = {d["row"]: d["label"] for d in big}
    counts = {k: [by[r] for r in p["class_shift"]].count(k) for k in {by[r] for r in p["class_shift"]}}
    five = {k for k, v in counts.items() if v >= 4}
    assert sum(counts.values()) == 40
    assert len(five) >= 5 and sum(counts[k] for k in sorted(five, key=counts.get)[-5:]) >= 20


def test_plan_uses_every_available_document_of_a_small_language():
    p = plan_scenarios(pool(), 20, "German", queue_of=QUEUE)  # German has 52 docs, enough
    assert len(p["language_shift"]) == 20
    small = [dict(d, language="Swedish" if d["row"] < 5 else d["language"]) for d in pool()]
    assert len(plan_scenarios(small, 20, "Swedish", queue_of=QUEUE)["language_shift"]) == 5


def test_plan_fails_when_the_pool_is_too_small():
    with pytest.raises(ValueError):
        plan_scenarios(pool()[:50], 20, "German", queue_of=QUEUE)
    with pytest.raises(ValueError):
        plan_scenarios(pool(), 20, "Klingon", queue_of=QUEUE)


def test_corrupt_truncates_corrupts_and_is_seeded():
    text = "Account 1001 balance 5000 for Olivia, message from the customer. " * 20
    out = corrupt(text, random.Random(0))
    assert len(out) <= len(text) * 0.2 + 1
    assert corrupt(text, random.Random(0)) == out != text[: len(out)]
    assert corrupt("x", random.Random(0), keep=0.0) in {"x", ""}


def test_windows_group_by_id_and_last_record_wins():
    recs = [rec("baseline-1"), rec("baseline-1", conf=0.2), rec("class_shift-7"), rec("other-3"), rec("noisy-12")]
    w = windows(recs)
    assert set(w) == {"baseline", "class_shift", "noisy"}
    assert [r["encoder_conf"] for r in w["baseline"]] == [0.2]


def test_write_report_keeps_the_text_around_the_tables(tmp_path):
    path = tmp_path / "m.md"
    write_report("first", path)
    path.write_text(path.read_text().replace(END, END + "\n\nMy analysis."))
    write_report("second", path)
    text = path.read_text()
    assert "second" in text and "first" not in text and "My analysis." in text and text.count(START) == 1
