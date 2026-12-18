import json
from collections import Counter

from serving.client_classifier import messages
from training.common import split_train_val
import pytest

from training.llm_data import (IGNORE, answer, completion_text, grpo_prompt_positions, parse_answer, per_class_sample,
                               reward, sft_example, split_positions, stack_lora,
                               stack_lora_config, stopped_early, tokenize_example, top_confused_pairs,
                               validation_metrics)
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


def test_reward_is_1_for_the_label_0_for_a_wrong_one_and_minus_1_for_invalid():
    assert reward(answer("MT940"), "MT940", LABELS) == 1.0
    assert reward('{"label":"MT940"}', "MT940", LABELS) == 1.0  # either whitespace form
    assert reward(answer("CSV"), "MT940", LABELS) == 0.0
    for bad in ["not json", "{}", '{"label": "Invoice"}', '{"label": 3}', '{ "label": "MT940"', ""]:
        assert reward(bad, "MT940", LABELS) == -1.0


def test_top_confused_pairs_counts_both_directions_and_skips_invalid():
    gold = ["a", "b", "a", "c", "a", "b"]
    pred = ["b", "a", "c", "a", None, "b"]
    # a/b: 2 errors (a->b, b->a); a/c: 2 errors (a->c, c->a); the None and the correct b are ignored
    assert top_confused_pairs(gold, pred) == [("a", "b"), ("a", "c")]  # tie broken alphabetically
    assert top_confused_pairs(gold, pred, n=1) == [("a", "b")]
    assert top_confused_pairs(["a"], ["a"]) == []


GRPO_LABELS = [c for c in "abcdefghij" for _ in range(50)]  # 10 classes x 50 positions


def test_grpo_prompts_skip_used_positions_and_do_not_repeat():
    used = per_class_sample(GRPO_LABELS, 10)
    got = grpo_prompt_positions(GRPO_LABELS, list(range(500)), used, [("a", "b")], n=100)
    assert len(got) == len(set(got)) == 100
    assert not set(got) & set(used)
    assert got == sorted(got)


def test_grpo_prompts_cap_the_confused_classes_at_max_share():
    got = grpo_prompt_positions(GRPO_LABELS, list(range(500)), [], [("a", "b")], n=100, max_share=0.5)
    shares = Counter(GRPO_LABELS[i] for i in got)
    assert shares["a"] + shares["b"] == 50  # exactly the cap, split evenly
    assert shares["a"] == shares["b"] == 25
    assert all(shares[c] > 0 for c in "cdefghij")  # the others are all there too


def test_grpo_prompts_fall_back_when_the_confused_classes_run_out():
    # only 40 unused documents per class, so 2 classes give at most 80 of the 50% = 100 asked for
    used = [i for i in range(500) if i % 50 < 10]
    got = grpo_prompt_positions(GRPO_LABELS, list(range(500)), used, [("a", "b")], n=200)
    assert len(got) == 200
    assert sum(GRPO_LABELS[i] in "ab" for i in got) == 80


def test_grpo_prompts_are_deterministic_and_seeded():
    args = (GRPO_LABELS, list(range(500)), [], [("c", "d")])
    assert grpo_prompt_positions(*args, n=60) == grpo_prompt_positions(*args, n=60)
    assert grpo_prompt_positions(*args, n=60) != grpo_prompt_positions(*args, n=60, seed=1)


def test_grpo_prompts_without_pairs_are_balanced_over_all_classes():
    got = grpo_prompt_positions(GRPO_LABELS, list(range(500)), [], [], n=100)
    assert Counter(Counter(GRPO_LABELS[i] for i in got).values()) == {10: 10}


def test_completion_text_takes_the_chat_content_and_drops_the_stop_string():
    chat = [{"role": "assistant", "content": '{ "label": "MT940" }<|im_end|>'}]
    assert completion_text(chat) == '{ "label": "MT940" }'
    assert completion_text('{ "label": "CSV" }') == '{ "label": "CSV" }'
    assert reward(completion_text(chat), "MT940", LABELS) == 1.0  # the raw text would be -1


def _lora(rng, r, d_in=6, d_out=4):
    key = "base_model.model.model.layers.0.self_attn.q_proj.lora_{}.weight"
    return {key.format("A"): rng.normal(size=(r, d_in)), key.format("B"): rng.normal(size=(d_out, r))}


def test_stack_lora_adds_the_two_weight_updates_exactly():
    import numpy as np

    rng = np.random.default_rng(0)
    one, two = _lora(rng, 3), _lora(rng, 2)
    both = stack_lora(one, two)
    delta = lambda t: t[[k for k in t if "lora_B" in k][0]] @ t[[k for k in t if "lora_A" in k][0]]  # noqa: E731
    assert [t.shape for t in both.values()] == [(5, 6), (4, 5)]
    assert np.allclose(delta(both), delta(one) + delta(two))


def test_stack_lora_refuses_mismatched_or_foreign_tensors():
    import numpy as np

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        stack_lora(_lora(rng, 2), {"other.lora_A.weight": np.zeros((2, 6))})
    with pytest.raises(ValueError):
        stack_lora({"w.bias": np.zeros(2)}, {"w.bias": np.zeros(2)})


def test_stack_lora_config_adds_rank_and_alpha_and_needs_the_same_scale():
    cfg = dict(r=16, lora_alpha=32, target_modules=["q_proj"], base_model_name_or_path="x")
    assert stack_lora_config(cfg, cfg) == dict(cfg, r=32, lora_alpha=64)
    with pytest.raises(ValueError):
        stack_lora_config(cfg, dict(cfg, lora_alpha=16))
    with pytest.raises(ValueError):
        stack_lora_config(cfg, dict(cfg, target_modules=["k_proj"]))
    two = dict(cfg, target_modules=["q_proj", "k_proj"])  # PEFT writes the modules in set order
    assert stack_lora_config(two, dict(two, target_modules=["k_proj", "q_proj"]))["r"] == 32


def test_stopped_early_needs_two_drops_in_a_row():
    assert not stopped_early([0.9, 0.8])  # one check is not a trend
    assert not stopped_early([0.9, 0.8, 0.85])  # fell once, then recovered
    assert not stopped_early([0.9, 0.9, 0.9])  # equal is not a drop
    assert stopped_early([0.9, 0.95, 0.9, 0.85])
