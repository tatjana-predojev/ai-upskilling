"""Quality and calibration metrics. Pure functions over parallel lists."""

import math
from itertools import groupby

from sklearn.metrics import f1_score


def accuracy(correct: list[bool]) -> float:
    return sum(correct) / len(correct)


def macro_f1(gold: list[str], pred: list[str], labels: list[str]) -> float:
    return float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0))


def reliability_bins(confidence: list[float], correct: list[bool],
                     n_bins: int = 10) -> list[tuple[int, float, float]]:
    """(count, mean confidence, accuracy) for equal-width bins [i/n, (i+1)/n); 1.0 is in the last.

    Empty bins are (0, nan, nan).
    """
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for c, ok in zip(confidence, correct, strict=True):
        bins[min(int(c * n_bins), n_bins - 1)].append((c, ok))
    return [(len(b), sum(c for c, _ in b) / len(b), sum(ok for _, ok in b) / len(b)) if b
            else (0, math.nan, math.nan) for b in bins]


def expected_calibration_error(confidence: list[float], correct: list[bool], n_bins: int = 10) -> float:
    """Mean |accuracy - confidence| over the bins, weighted by bin size."""
    return sum(n * abs(acc - conf) for n, conf, acc in reliability_bins(confidence, correct, n_bins)
               if n) / len(correct)


def accuracy_at_coverage(confidence: list[float], correct: list[bool], coverage: float) -> float:
    """Accuracy on the most confident `coverage` share of documents.

    Documents tied on confidence at the cut count with their group's average accuracy, so the
    result does not depend on file order.
    """
    keep = math.ceil(coverage * len(correct) - 1e-9)
    ranked = sorted(zip(confidence, correct, strict=True), key=lambda x: -x[0])
    taken, right = 0, 0.0
    for _, group in groupby(ranked, key=lambda x: x[0]):
        oks = [ok for _, ok in group]
        use = min(len(oks), keep - taken)
        right += use * sum(oks) / len(oks)
        taken += use
        if taken == keep:
            break
    return right / keep
