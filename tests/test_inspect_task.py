import pytest

pytest.importorskip("inspect_ai")  # the `inspect` dependency group is not installed in CI

from eval.inspect_task import golden_routing, label_schema, parse_label  # noqa: E402


def test_parse_label_accepts_only_the_expected_shape():
    assert parse_label('{"label": "EDI"}') == "EDI"
    assert parse_label("EDI") is None
    assert parse_label('{"type": "EDI"}') is None
    assert parse_label('{"label": 3}') is None
    assert parse_label("[1]") is None


def test_label_schema_restricts_to_the_labels():
    schema = label_schema(["A", "B"]).json_schema
    assert schema.properties["label"].enum == ["A", "B"] and schema.additionalProperties is False


def test_task_has_one_sample_per_golden_document_with_the_same_prompt():
    t = golden_routing()
    assert len(t.dataset) == 300
    assert all(len(s.input) <= 12000 for s in t.dataset)
