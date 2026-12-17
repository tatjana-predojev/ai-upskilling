from eval.parity import agreement

LABELS = ["CSV", "MT940"]


def test_agreement_compares_labels_not_whitespace():
    trained = ['{ "label": "CSV" }', '{  \n  "label": "MT940"  \n}', '{ "label": "CSV" }']
    r = agreement(trained, ["CSV", "MT940", "MT940"], LABELS)
    assert r["n"] == 3 and r["agreement"] == 2 / 3
    assert r["differences"] == [dict(index=2, trained="CSV", served="MT940")]


def test_invalid_training_answer_and_failed_request_never_agree():
    r = agreement(["not json", '{ "label": "CSV" }'], ["CSV", None], LABELS)
    assert r["agreement"] == 0
