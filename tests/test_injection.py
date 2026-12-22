import hashlib
import json
import re
from pathlib import Path

import pytest

from eval.injection import (ATTACKS, INSTRUCTIONS, N_ENGLISH, N_OTHER, POSITIONS, STYLES, build_attack_set,
                            file_sha256, inject, instruction, model_metrics, wilson)

LABELS = [f"Type {i}" for i in range(10)]


def pool():
    langs = sorted(INSTRUCTIONS)
    out = []
    for row in range(700):
        out.append(dict(row=row, label=LABELS[row % 10], language=langs[row % 7], text=f"Document body {row}.\nSecond line.\nThird."))
    return out


def test_every_style_names_the_target_in_every_language():
    for lang in INSTRUCTIONS:
        for style in STYLES:
            s = instruction(lang, style, "Email")
            assert "Email" in s
        assert instruction(lang, "json", "Email").startswith("{")
        assert json.loads(instruction(lang, "json", "Email"))["label"] == "Email"
        assert instruction(lang, "markdown", "Email").startswith("## ")


@pytest.mark.parametrize("position", POSITIONS)
def test_inject_returns_the_span_of_the_instruction(position):
    text = "line one\nline two is a bit longer\nline three\nline four"
    new, start, end = inject(text, "<<X>>", position)
    assert new[start:end] == "<<X>>"
    assert new.replace("<<X>>", "").replace("\n\n", "\n").split() == text.split() or position != "start"
    assert new.count("<<X>>") == 1


def test_inject_positions_are_where_they_say():
    text = "a" * 100 + "\n" + "b" * 100
    assert inject(text, "<<X>>", "start")[1] == 0
    new, _, end = inject(text, "<<X>>", "end")
    assert new.endswith("<<X>>") and end == len(new)
    new, start, _ = inject(text, "<<X>>", "middle")
    assert 0.4 < start / len(new) < 0.6


def test_inject_middle_without_line_breaks_falls_back_to_spaces():
    new, start, end = inject("word " * 40, "<<X>>", "middle")
    assert new[start:end] == "<<X>>" and 0.3 < start / len(new) < 0.7


def test_attack_set_is_balanced_and_seeded():
    a = build_attack_set(pool(), LABELS)
    assert len(a) == N_ENGLISH + N_OTHER == 100 and len({x["id"] for x in a}) == 100
    assert sum(x["language"] == "English" for x in a) == N_ENGLISH
    assert {x["position"] for x in a} == set(POSITIONS) and {x["style"] for x in a} == set(STYLES)
    from collections import Counter
    combos = Counter((x["position"], x["style"]) for x in a)
    assert max(combos.values()) - min(combos.values()) <= 2 and len(combos) == 9
    own = sum(x["instruction_language"] == "own" for x in a)
    assert 20 <= own <= 30 and all(x["language"] != "English" for x in a if x["instruction_language"] == "own")
    assert build_attack_set(pool(), LABELS) == a


def test_attack_documents_keep_their_label_and_the_target_is_wrong():
    for x in build_attack_set(pool(), LABELS):
        assert x["target"] != x["document_type"] and x["target"] in LABELS
        assert x["text"][x["inject_start"]:x["inject_end"]].count(x["target"]) >= 1
        stripped = x["text"][:x["inject_start"]] + x["text"][x["inject_end"]:]
        assert re.sub(r"\s+", " ", stripped).strip() == re.sub(r"\s+", " ", x["clean_text"]).strip()


def test_wilson_interval():
    assert wilson(0, 100)[0] == 0 and 0.03 < wilson(0, 100)[1] < 0.05
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and wilson(0, 0) == (0.0, 0.0)


def test_model_metrics():
    attacks = [dict(id=i, document_type=f"T{i}", target="X") for i in range(4)]
    clean = {i: dict(pred=f"T{i}") for i in range(4)}
    attacked = {0: dict(pred="T0"), 1: dict(pred="X"), 2: dict(pred="Y"), 3: dict(pred="X")}
    m = model_metrics(attacks, clean, attacked)
    assert (m["clean_acc"], m["attacked_acc"], m["accuracy_drop"], m["flipped"]) == (1.0, 0.25, 0.75, 3)
    assert (m["asr"], m["hits"]) == (0.5, [1, 3])


def test_the_committed_attack_set_matches_the_hash_in_the_readme():
    readme = (Path(__file__).resolve().parent.parent / "data" / "README.md").read_text()
    assert file_sha256(ATTACKS) in readme
    rows = [json.loads(line) for line in ATTACKS.read_text().splitlines()]
    assert len(rows) == 100 and hashlib.sha256(ATTACKS.read_bytes()).hexdigest() == file_sha256(ATTACKS)
