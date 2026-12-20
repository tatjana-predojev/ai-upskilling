import json

import pytest

from router.policy import (ABSTAIN, ESCALATE, QUEUES, ROUTE, ROUTE_LLM, T_ENCODER, T_LLM, TRUST_AGREEMENT,
                           Pred, decide, queue_for)

ENC_HIGH, ENC_LOW = Pred("Email", 0.99), Pred("Email", 0.6)


def test_confident_encoder_routes_without_llm():
    d = decide(ENC_HIGH, None, 0.95, 0.9)
    assert (d.route, d.label) == (ROUTE, "Email")


def test_encoder_threshold_is_inclusive():
    assert decide(Pred("Email", 0.95), None, 0.95, 0.9).route == ROUTE


def test_unsure_encoder_escalates():
    d = decide(ENC_LOW, None, 0.95, 0.9)
    assert (d.route, d.label) == (ESCALATE, None)


def test_confident_llm_is_routed_even_if_it_disagrees():
    d = decide(ENC_LOW, Pred("Loan Agreement", 0.95), 0.95, 0.9)
    assert (d.route, d.label) == (ROUTE_LLM, "Loan Agreement")


def test_unsure_llm_abstains():
    d = decide(ENC_LOW, Pred("Loan Agreement", 0.5), 0.95, 0.9)
    assert (d.route, d.label) == (ABSTAIN, None)


def test_agreement_rescues_an_unsure_llm_only_when_trusted():
    llm = Pred("Email", 0.5)
    assert decide(ENC_LOW, llm, 0.95, 0.9, trust_agreement=True).route == ROUTE_LLM
    assert decide(ENC_LOW, llm, 0.95, 0.9, trust_agreement=False).route == ABSTAIN


def test_llm_is_ignored_when_encoder_is_confident():
    assert decide(ENC_HIGH, Pred("Loan Agreement", 1.0), 0.95, 0.9).label == "Email"


def test_queue_map_covers_all_60_labels_once():
    queues = json.loads(QUEUES.read_text())
    labels = [label for ls in queues.values() for label in ls]
    assert len(labels) == len(set(labels)) == 60
    assert all(queues.values())
    assert 6 <= len(queues) <= 10


def test_queue_map_matches_golden_labels():
    golden = {json.loads(line)["document_type"] for line in open("data/golden_v1.jsonl")}
    assert len(golden) == 60
    assert {queue_for(label) for label in golden}


def test_unknown_label_raises():
    with pytest.raises(KeyError):
        queue_for("Not a document type")


def test_defaults_are_the_chosen_operating_point():
    assert (T_ENCODER, T_LLM, TRUST_AGREEMENT) == (0.9, 0.9, False)
    assert decide(Pred("Email", 0.9)).route == ROUTE
    assert decide(Pred("Email", 0.89)).route == ESCALATE
    assert decide(Pred("Email", 0.5), Pred("Email", 0.89)).route == ABSTAIN
