import json
from collections import Counter

from serving.client_classifier import messages
from training.common import split_train_val
import pytest

from training.llm_data import (IGNORE, answer, parse_answer, per_class_sample, sft_example,
                               split_positions, tokenize_example, validation_metrics)
from tests.test_training_common import doc

LABELS = ["CSV", "MT940", "Naïve Café"]


def test_answer_format_is_pinned():
    # the base model's shorter answer under the strict schema (see answer() for how we found it)
    assert answer("MT940") == '{ "label": "MT940" }'
    assert answer("Naïve Café") == '{ "label": "Naïve Café" }'  # not escaped to ï


def test_answer_is_valid_json_with_the_label():
    for label in LABELS + ['has "quotes"']:
        assert json.loads(answer(label)) == {"label": label}


def test_sft_example_is_the_harness_prompt_plus_the_answer():
    text = "x" * 13000
    msgs = sft_example(text, "CSV", LABELS)["messages"]
    assert msgs[:2] == messages(text, LABELS)
    assert len(msgs[1]["content"]) == 12000  # the cut comes from messages(), not copied here
    assert msgs[2] == {"role": "assistant", "content": answer("CSV")}
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]


def test_per_class_sample_takes_at_most_k_per_class():
    labels = ["a"] * 10 + ["b"] * 3 + ["c"] * 6
    picked = per_class_sample(labels, 4)
    assert Counter(labels[i] for i in picked) == {"a": 4, "b": 3, "c": 4}
    assert picked == sorted(set(picked))


def test_per_class_sample_is_deterministic_and_seeded():
    labels = ["a"] * 50 + ["b"] * 50
    assert per_class_sample(labels, 10) == per_class_sample(labels, 10)
    assert per_class_sample(labels, 10, seed=1) != per_class_sample(labels, 10, seed=0)


def test_per_class_sample_does_not_depend_on_other_classes():
    labels = ["a"] * 20 + ["b"] * 20
    only_a = per_class_sample(labels[:20], 5)
    assert [i for i in per_class_sample(labels, 5) if i < 20] == only_a


def test_per_class_sample_is_nested_in_k():
    labels = ["a"] * 30 + ["b"] * 30
    assert set(per_class_sample(labels, 5)) <= set(per_class_sample(labels, 10))


def test_split_positions_drops_golden_before_and_llm_sample_after_the_split():
    types = ["a"] * 60 + ["b"] * 60
    texts = [doc(i, 60) for i in range(120)]
    golden, llm = [texts[0]], [texts[5], texts[70]]
    out = split_positions(texts, types, golden, llm)

    assert out["dropped_golden"] == 1 and len(out["texts"]) == 119
    assert texts[0] not in out["texts"]
    # the validation split is the encoder's: golden leaks dropped, nothing else
    assert out["val"] == split_train_val(out["types"])[1]
    assert not {out["texts"][i] for i in out["train"]} & set(llm)
    assert out["dropped_llm_sample"] == 2  # both sample documents fell into train
    assert len(out["train"]) + len(out["val"]) + out["dropped_llm_sample"] == 119
    assert not set(out["train"]) & set(out["val"])


class CharTokenizer:
    """One token per character, with a ChatML-like template: enough to test the masking."""

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_tokenize_example_puts_the_loss_on_the_completion_only():
    ex = sft_example("doc", "CSV", LABELS)
    tok = tokenize_example(CharTokenizer(), ex, max_len=10**4)
    trained = "".join(chr(t) for t, y in zip(tok["input_ids"], tok["labels"]) if y != IGNORE)
    assert trained == answer("CSV") + "<|im_end|>\n"
    assert all(y == IGNORE for y in tok["labels"][:len("<|im_start|>assistant\n")])
    assert len(tok["labels"]) == len(tok["input_ids"]) == len(tok["attention_mask"])
    assert [t for t, y in zip(tok["input_ids"], tok["labels"]) if y != IGNORE] == \
        [y for y in tok["labels"] if y != IGNORE]


def test_tokenize_example_refuses_to_truncate():
    with pytest.raises(ValueError):
        tokenize_example(CharTokenizer(), sft_example("doc", "CSV", LABELS), max_len=50)


def test_parse_answer_accepts_both_whitespace_forms_the_base_model_writes():
    assert parse_answer('{ "label": "CSV" }', LABELS) == "CSV"
    assert parse_answer('{  \n  "label": "CSV"  \n}', LABELS) == "CSV"
    assert parse_answer('{"label":"Naïve Café"}', LABELS) == "Naïve Café"


@pytest.mark.parametrize("text", ["", "CSV", "{", '{"label": "Other"}', '{"x": "CSV"}', '["CSV"]',
                                  '{"label": 3}', '{"label": null}'])
def test_parse_answer_rejects_invalid_answers(text):
    assert parse_answer(text, LABELS) is None


def test_validation_metrics_count_invalid_answers_as_wrong():
    gold = ["CSV", "CSV", "MT940", "MT940"]
    answers = [answer("CSV"), "not json", answer("MT940"), answer("CSV")]
    m = validation_metrics(gold, answers, LABELS)
    assert m["n"] == 4 and m["accuracy"] == 0.5 and m["invalid_share"] == 0.25
    assert 0 < m["macro_f1"] < 0.5  # the unused third label contributes an F1 of 0
