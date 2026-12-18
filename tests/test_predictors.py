import math

import pytest

from eval.predict import read_jsonl, run_cached
from eval.predictors import Prediction, label_confidence


def test_label_confidence_sums_only_label_tokens():
    content = '{"label": "Bank Statement"}'
    tokens = [('{"label": "', -5.0), ("Bank", -0.1), (" Statement", -0.2), ('"}', -7.0)]
    assert label_confidence(content, "Bank Statement", tokens) == pytest.approx(math.exp(-0.3))


def test_label_confidence_includes_tokens_straddling_the_value():
    tokens = [('{"label":"E', -0.5), ('DI"}', -0.25)]
    assert label_confidence('{"label":"EDI"}', "EDI", tokens) == pytest.approx(math.exp(-0.75))


def test_label_confidence_rejects_mismatched_tokens():
    assert label_confidence('{"label":"EDI"}', "EDI", [("EDI", -0.1)]) is None


def test_label_confidence_ignores_trailing_end_token():
    tokens = [('{"label":"', 0.0), ("EDI", -0.5), ('"}', 0.0), ("<|im_end|>", -3.0)]
    assert label_confidence('{"label":"EDI"}', "EDI", tokens) == pytest.approx(math.exp(-0.5))


class FakePredictor:
    name = "fake"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.seen += texts
        return [Prediction(None, None, 0.1, error="boom") if t == "bad"
                else Prediction("A", 0.9, 0.1) for t in texts]


def test_run_cached_calls_only_for_missing_ids_and_skips_failures(tmp_path):
    docs = [dict(id=i, text=t, document_type="A") for i, t in enumerate(["x", "bad", "y"])]
    path = tmp_path / "fake_golden.jsonl"
    fake = FakePredictor()

    assert run_cached("fake", lambda: fake, docs[:2], path) == (1, ["boom"])
    assert run_cached("fake", lambda: fake, docs, path) == (1, ["boom"])
    assert fake.seen == ["x", "bad", "bad", "y"]
    assert [r["id"] for r in read_jsonl(path)] == [0, 2]


def test_label_confidence_with_the_fine_tuned_answer_format():
    content = '{ "label": "MT940" }'
    tokens = [('{ "', -2.0), ("label", -1.0), ('":', -0.1), (' "', -0.1), ("MT", -0.3), ("940", -0.05),
              ('"', -0.01), (" }", -0.02), ("<|im_end|>", -0.5)]
    assert label_confidence(content, "MT940", tokens) == pytest.approx(math.exp(-0.35))  # only "MT" and "940" overlap the value


def test_qwen_adapters_are_self_hosted_models():
    from serving.client_classifier import MODELS, is_self_hosted

    assert is_self_hosted("qwen") and is_self_hosted("qwen-sft") and not is_self_hosted("openai")
    assert is_self_hosted("qwen-grpo")
    assert MODELS["qwen-sft"]["api_base"] == MODELS["qwen"]["api_base"]
    assert MODELS["qwen-sft"]["model"] == "hosted_vllm/qwen-sft"
    assert MODELS["qwen-grpo"]["api_base"] == MODELS["qwen"]["api_base"]
    assert MODELS["qwen-grpo"]["model"] == "hosted_vllm/qwen-grpo"
