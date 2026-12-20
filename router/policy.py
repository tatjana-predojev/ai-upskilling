"""Cascade policy: encoder first, LLM when the encoder is unsure, a human when both are.

Pure functions. Confidences are the encoder's temperature-scaled `confidence_calibrated` and the
LLM's label log-probability confidence.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

QUEUES = Path(__file__).resolve().parent.parent / "data" / "queues.json"

ROUTE = "route"  # the encoder is confident
ESCALATE = "escalate"  # ask the LLM
ROUTE_LLM = "route_llm"  # the LLM is confident
ABSTAIN = "abstain"  # send to human review


@dataclass(frozen=True)
class Pred:
    label: str
    confidence: float


@dataclass(frozen=True)
class Decision:
    route: str
    label: str | None  # None when abstaining or escalating


def decide(encoder: Pred, llm: Pred | None = None, t_encoder: float = 0.99, t_llm: float = 0.9,
           trust_agreement: bool = True) -> Decision:
    """Decide what to do with a document.

    Without an LLM answer: `route` if the encoder confidence is at least `t_encoder`, else `escalate`.
    With one: `route_llm` if the LLM confidence is at least `t_llm`, else `abstain`. With
    `trust_agreement`, an LLM that returns the encoder's label also counts as confident, because two
    independent models agreeing is evidence enough.
    """
    if encoder.confidence >= t_encoder:
        return Decision(ROUTE, encoder.label)
    if llm is None:
        return Decision(ESCALATE, None)
    if llm.confidence >= t_llm or (trust_agreement and llm.label == encoder.label):
        return Decision(ROUTE_LLM, llm.label)
    return Decision(ABSTAIN, None)


@lru_cache(maxsize=1)
def _label_to_queue() -> dict[str, str]:
    out: dict[str, str] = {}
    for queue, labels in json.loads(QUEUES.read_text()).items():
        for label in labels:
            if label in out:
                raise ValueError(f"{label!r} is in both {out[label]!r} and {queue!r}")
            out[label] = queue
    return out


def queue_for(label: str) -> str:
    """The back-office queue for a document type. Raises KeyError for an unknown label."""
    return _label_to_queue()[label]
