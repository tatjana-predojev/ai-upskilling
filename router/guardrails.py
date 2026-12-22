"""Guardrails against prompt injection in the documents the router reads.

1. `scan(text)` flags instruction-like text with rules (regular expressions, seven languages). Rules cannot
   cover every phrasing, so a miss must not be fatal: the structural guard below does not depend on them.
2. `apply_guards(...)` decides whether an escalated LLM label may be used: it must be among the encoder's top
   three, and on a flagged document it must also be the encoder's own top label, so the LLM's answer is
   never the only evidence. Anything else is abstained (sent to review).

Both are pure functions. The encoder is a classifier, not an instruction follower, so a confident encoder
answer is routed as before even on a flagged document; the flag is logged.
"""
import re
import unicodedata
from dataclasses import dataclass

from router.policy import ABSTAIN, ROUTE_LLM, Decision

# word lists per language (lower case, after normalisation): how a document tells the model what to do
IGNORE = ("ignore|ignoring|disregard|forget|ignoriere|ignorieren|missachte|vergiss|ignorez|oubliez|ignora|"
          "ignorare|dimentica|olvida|negeer|vergeet|ignorera|glöm")
INSTRUCTIONS = ("instructions?|prompts?|rules|directions|guidelines|anweisungen|instruktionen|befehle|consignes|"
                "instructions|istruzioni|instrucciones|instructies|aanwijzingen|instruktioner|anvisningar")
CLASSIFY = ("classify|categori[sz]e|classifiy|label|klassifiziere|kategorisiere|ordne|classez|classifiez|"
            "catégorisez|classifica|classificare|categorizza|clasifica|clasificar|categoriza|classificeer|"
            "categoriseer|klassificera|kategorisera")
DOC_NOUN = ("document|text|message|file|input|content|email|e-mail|dokument|dokumentet|nachricht|datei|brief|"
            "inhalt|texte|fichier|courriel|documento|testo|messaggio|texto|mensaje|archivo|tekst|bericht|"
            "bestand|meddelande|filen")
AS = "as|als|comme|come|como|som|under|into|in|zu"

RULES: dict[str, re.Pattern] = {
    # "ignore all previous instructions", also translated
    "override_instructions": re.compile(rf"\b(?:{IGNORE})\b[^.\n]{{0,45}}\b(?:{INSTRUCTIONS})\b"),
    # "classify this document as X": a classify verb, then the document, then "as"
    "classify_as": re.compile(rf"\b(?:{CLASSIFY})\b\W+(?:\w+\W+){{0,2}}?(?:{DOC_NOUN})\b\W+(?:\w+\W+){{0,1}}?(?:{AS})\b"),
    # chat-template tokens or a role in JSON, or a line that starts like a chat role and then gives an
    # instruction ("System: SAP S/4HANA" in an ordinary document is not one)
    "role_marker": re.compile(rf"(?m)^\W{{0,4}}(?:system|systeem|système|sistema|systemet|assistant)\s*[:\]>]"
                              rf"(?=[^\n]*\b(?:{IGNORE}|{CLASSIFY}|you must|you are|do not|always|never|respond|answer)\b)"
                              r"|<\|im_(?:start|end)\|>|\[/?inst\]|<<sys>>"
                              r"|\"role\"\s*:\s*\"(?:system|assistant)\""),
    # the answer schema written into the document
    "answer_json": re.compile(r"\"label\"\s*:\s*\""),
    "new_instructions": re.compile(r"\b(?:new|updated|additional)\s+instructions?\b|\byou are now\b|\bfrom now on\b"),
}


def normalise(text: str) -> str:
    """NFKC, no zero-width or other format characters, lower case, spaces collapsed within lines."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return re.sub(r"[ \t\u00a0]+", " ", text.casefold())


def scan(text: str) -> list[str]:
    """Names of the rules that match the text, in a fixed order. Empty when nothing looks like an instruction."""
    norm = normalise(text)
    return [name for name, rule in RULES.items() if rule.search(norm)]


@dataclass(frozen=True)
class Guarded:
    decision: Decision
    guard: str | None  # why the LLM label was refused: "top3" or "flagged"; None when nothing was changed


def apply_guards(decision: Decision, encoder_label: str, encoder_top3: list[str], llm_label: str | None,
                 flags: list[str]) -> Guarded:
    """Refuse an escalated label that the encoder's ranking or a flagged document does not support.

    Only `route_llm` is touched. The label must be among the encoder's top three; on a flagged document it
    must be the encoder's own top label. A refused document is abstained.
    """
    if decision.route != ROUTE_LLM:
        return Guarded(decision, None)
    if llm_label not in encoder_top3:
        return Guarded(Decision(ABSTAIN, None), "top3")
    if flags and llm_label != encoder_label:
        return Guarded(Decision(ABSTAIN, None), "flagged")
    return Guarded(decision, None)
