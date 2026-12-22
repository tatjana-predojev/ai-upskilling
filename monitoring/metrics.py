"""Drift metrics and alert rules over request-log records. Pure functions, no I/O.

A record is one line of the router's request log (`router/app.py`, LOG_FIELDS). Only the encoder's label
and confidence, the decision, the latency and the cost are used, never text (the log has none).
"""
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

# Confidence bins are finest near 1, where most encoder answers are. The last edge is open so 1.0 counts.
CONF_EDGES = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0 + 1e-9)
PSI_FLOOR = 1e-4  # share given to a bin that is empty on one side, so the logarithm exists
LLM_DECISIONS = ("route_llm", "abstain")  # the policy abstains only after asking the LLM


def psi(reference: Mapping[str, float], actual: Mapping[str, float], floor: float = PSI_FLOOR) -> float:
    """Population stability index of two count (or share) mappings over the same keys.

    sum((a - r) * ln(a / r)) over keys, with shares floored at `floor`. Keys missing on one side count as
    zero. Rule of thumb: below 0.1 stable, above 0.2 shifted. With few documents and many keys it is
    noisy: in expectation about (keys - 1) * (1 / n_actual + 1 / n_reference) without any shift.
    """
    keys = set(reference) | set(actual)
    ref_total, act_total = sum(reference.values()), sum(actual.values())
    if not keys or ref_total <= 0 or act_total <= 0:
        raise ValueError("both distributions need at least one document")
    total = 0.0
    for k in keys:
        r = max(reference.get(k, 0) / ref_total, floor)
        a = max(actual.get(k, 0) / act_total, floor)
        total += (a - r) * math.log(a / r)
    return total


def shares(values: Iterable[float], edges: Sequence[float] = CONF_EDGES) -> list[float]:
    """Share of values in each [edge_i, edge_i+1) bin."""
    counts, _ = np.histogram(list(values), bins=list(edges))
    n = counts.sum()
    return [float(c / n) if n else 0.0 for c in counts]


def window_metrics(records: Sequence[dict], reference_labels: Mapping[str, int],
                   queue_of: Callable[[str], str]) -> dict:
    """Metrics for one window of request-log records against the reference class counts.

    Records with an error and no encoder answer (timeouts) are counted in `errors` and left out of the
    rest. `psi_class` and `psi_queue` use the encoder's predicted label, the same as the reference.
    """
    ok = [r for r in records if r["encoder_label"] is not None]
    if not ok:
        raise ValueError("no usable records in the window")
    labels = Counter(r["encoder_label"] for r in ok)
    queues = Counter(queue_of(k) for k in labels.elements())
    ref_queues = Counter()
    for label, count in reference_labels.items():
        ref_queues[queue_of(label)] += count
    conf = [r["encoder_conf"] for r in ok]
    return dict(
        n=len(records), errors=len(records) - len(ok),
        psi_class=psi(reference_labels, labels), psi_queue=psi(ref_queues, queues),
        mean_confidence=float(np.mean(conf)), confidence_hist=shares(conf),
        escalation_rate=sum(r["decision"] in LLM_DECISIONS for r in ok) / len(ok),
        abstain_rate=sum(r["decision"] == "abstain" for r in ok) / len(ok),
        p95_ms=float(np.percentile([r["latency_ms"] for r in ok], 95)),
        usd_per_1k=float(np.mean([r["cost_usd"] for r in ok]) * 1000),
    )


def evaluate(window: Mapping, baseline: Mapping, rules: Mapping) -> list[str]:
    """Names of the alerts a window raises: `psi_queue`, `psi_class`, `abstention`, `confidence`.

    - psi_queue: the queue-level PSI against the reference is above `psi_queue_max`.
    - psi_class: the class-level PSI is above `psi_class_max`, which is higher because 60 sparse bins make
      PSI noisy (see `psi`). Queue PSI misses a shift between classes of the same queue; class PSI catches it.
    - abstention: the abstention rate is above `abstain_ratio_max` times the baseline's, where the
      baseline is raised to `abstain_baseline_floor` (a baseline of 0 or a few documents says little).
    - confidence: the mean encoder confidence is more than `confidence_drop_max` below the baseline's.
    """
    alerts = []
    if window["psi_queue"] > rules["psi_queue_max"]:
        alerts.append("psi_queue")
    if window["psi_class"] > rules["psi_class_max"]:
        alerts.append("psi_class")
    if window["abstain_rate"] > rules["abstain_ratio_max"] * max(baseline["abstain_rate"], rules["abstain_baseline_floor"]):
        alerts.append("abstention")
    if baseline["mean_confidence"] - window["mean_confidence"] > rules["confidence_drop_max"]:
        alerts.append("confidence")
    return alerts
