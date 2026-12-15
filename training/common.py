"""Pure helpers for the encoder (no torch), so they run and are tested on a laptop."""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split

from eval.golden import near_duplicates

SEED = 0


def label_list(types: list[str]) -> list[str]:
    """The class order used everywhere: sorted label names. Index = model output position."""
    return sorted(set(types))


def split_train_val(labels: list[str], val_share: float = 0.1,
                    seed: int = SEED) -> tuple[list[int], list[int]]:
    """Positions of a stratified train / validation split (same recipe as eval.classical.fit_lgbm)."""
    idx = list(range(len(labels)))
    train, val = train_test_split(idx, test_size=val_share, stratify=labels, random_state=seed)
    return sorted(train), sorted(val)


def leaking_positions(texts: list[str], reference: list[str], threshold: float = 0.8) -> set[int]:
    """Positions of texts that are exact copies or near-duplicates (MinHash Jaccard) of a reference text."""
    ref = set(reference)
    exact = {i for i, t in enumerate(texts) if t in ref}
    rest = [i for i in range(len(texts)) if i not in exact]
    near = near_duplicates([texts[i] for i in rest], reference, threshold)
    return exact | {rest[i] for i in near}


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(logits: np.ndarray, gold: np.ndarray, temperature: float = 1.0) -> float:
    p = softmax(logits, temperature)
    return float(-np.log(np.clip(p[np.arange(len(gold)), gold], 1e-12, None)).mean())


def fit_temperature(logits: np.ndarray, gold: np.ndarray) -> float:
    """The single temperature T that minimises the validation NLL of softmax(logits / T)."""
    res = minimize_scalar(lambda log_t: nll(logits, gold, float(np.exp(log_t))),
                          bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def order_by_length(texts: list[str]) -> list[int]:
    """Positions sorted by length, so a batch holds similar lengths and padding is small."""
    return sorted(range(len(texts)), key=lambda i: len(texts[i]))


def restore_order(order: list[int], items: list) -> list:
    """Undo order_by_length: items[k] belongs to position order[k]."""
    out: list = [None] * len(items)
    for k, i in enumerate(order):
        out[i] = items[k]
    return out


def batches(n: int, size: int) -> list[range]:
    return [range(s, min(s + size, n)) for s in range(0, n, size)]
