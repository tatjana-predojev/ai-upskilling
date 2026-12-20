from eval.cascade import (MAX_ABSTAIN, Outcome, choose, error_overlap, meets_rule, point_metrics,
                          simulate)
from router.policy import ABSTAIN, ROUTE, ROUTE_LLM


def enc(i, pred, gold, conf):
    return dict(id=i, pred=pred, gold=gold, correct=pred == gold, confidence_calibrated=conf, latency_s=0.2, error=None)


def llm(i, pred, gold, conf):
    return dict(id=i, pred=pred, gold=gold, correct=pred == gold, confidence=conf, latency_s=1.0, error=None)


E_ = [enc(0, "A", "A", 0.99), enc(1, "A", "B", 0.5), enc(2, "A", "A", 0.5), enc(3, "A", "B", 0.5)]
L_ = [llm(0, "B", "A", 1.0), llm(1, "B", "B", 0.95), llm(2, "A", "A", 0.4), llm(3, "C", "B", 0.3)]


def test_simulate_paths_and_latency():
    out = simulate(E_, L_, 0.9, 0.9, trust_agreement=True)
    assert [o.route for o in out] == [ROUTE, ROUTE_LLM, ROUTE_LLM, ABSTAIN]
    assert [o.escalated for o in out] == [False, True, True, True]
    assert out[0].latency_s == 0.2 and out[1].latency_s == 1.2
    assert simulate(E_, L_, 0.9, 0.9, trust_agreement=False)[2].route == ABSTAIN


def test_point_metrics_charge_llm_only_for_escalated_documents():
    m = point_metrics(simulate(E_, L_, 0.9, 0.9), enc_cost=0.001, llm_cost=0.01)
    assert m["escalation"] == 0.75 and m["abstention"] == 0.25
    assert m["auto_accuracy"] == 1.0 and m["auto_share"] == 0.75
    assert abs(m["usd_per_1k"] - (0.001 + 0.01 * 0.75) * 1000) < 1e-9


def test_all_abstained_gives_nan_accuracy():
    m = point_metrics([Outcome(ABSTAIN, None, "A", True, 1.0)], 0.0, 0.0)
    assert m["auto_accuracy"] != m["auto_accuracy"]
    assert not meets_rule(m)


def pt(cost, acc, abst):
    return dict(usd_per_1k=cost, auto_accuracy=acc, abstention=abst)


def test_choose_takes_cheapest_point_meeting_the_rule():
    best, ok = choose([pt(5, 0.995, 0.01), pt(2, 0.992, 0.04), pt(1, 0.98, 0.0), pt(1, 0.995, MAX_ABSTAIN + 0.01)])
    assert ok and best["usd_per_1k"] == 2


def test_choose_falls_back_to_closest_point():
    best, ok = choose([pt(1, 0.90, 0.0), pt(2, 0.985, 0.02)])
    assert not ok and best["usd_per_1k"] == 2


def test_error_overlap_counts():
    o = error_overlap([dict(correct=False, pred="x"), dict(correct=False, pred="x"), dict(correct=True, pred="y")],
                      [dict(correct=False, pred="x"), dict(correct=True, pred="z"), dict(correct=False, pred="q")])
    assert (o["both_wrong"], o["same_wrong_label"], o["llm_fixes"], o["llm_breaks"]) == (1, 1, 1, 1)
