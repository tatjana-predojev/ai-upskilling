import numpy as np
import pytest

from training.common import (batches, fit_temperature, label_list, leaking_positions, nll,
                             order_by_length, restore_order, softmax, split_train_val)

WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho".split()


def doc(seed: int, n: int = 40) -> str:
    rng = np.random.default_rng(seed)
    return " ".join(rng.choice(WORDS, n)) + f" unique{seed}"


def test_label_list_is_sorted_and_unique():
    assert label_list(["b", "a", "b"]) == ["a", "b"]


def test_split_is_stratified_and_deterministic():
    labels = ["a"] * 50 + ["b"] * 50
    train, val = split_train_val(labels)
    assert train == split_train_val(labels)[0]
    assert not set(train) & set(val) and len(train) + len(val) == 100
    assert sum(labels[i] == "a" for i in val) == 5


def test_leaking_positions_finds_exact_and_near_copies():
    reference = [doc(1, 60), doc(2, 60)]
    near = reference[0] + " extra"
    texts = [doc(3, 60), near, reference[1], doc(4, 60)]
    assert leaking_positions(texts, reference) == {1, 2}


def test_softmax_rows_sum_to_one_and_temperature_flattens():
    p = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, 0.0]]))
    assert p.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert softmax(np.array([[1.0, 2.0]]), 10).max() < softmax(np.array([[1.0, 2.0]])).max()


def test_fit_temperature_cools_down_overconfident_logits():
    rng = np.random.default_rng(0)
    gold = rng.integers(0, 3, 600)
    logits = rng.normal(size=(600, 3))
    right = rng.random(600) < 0.7  # 70% accurate but logits are extremely confident
    for i, g in enumerate(gold):
        pick = g if right[i] else (g + 1) % 3
        logits[i, pick] += 15
    t = fit_temperature(logits, gold)
    assert t > 2
    assert nll(logits, gold, t) < nll(logits, gold)


def test_order_by_length_roundtrip():
    texts = ["ccc", "a", "bb", "dddd"]
    order = order_by_length(texts)
    assert [texts[i] for i in order] == ["a", "bb", "ccc", "dddd"]
    assert restore_order(order, [texts[i] for i in order]) == texts


def test_batches_cover_everything():
    assert [list(b) for b in batches(5, 2)] == [[0, 1], [2, 3], [4]]
