import json

import pytest

from eval.check import cached_macro_f1, golden_hash_problem, regressions

GOLDEN = [dict(id=1, document_type="A"), dict(id=2, document_type="B")]


def test_regressions_allows_a_drop_within_tolerance():
    assert regressions({"m": 0.93}, {"m": 0.95}, 0.05) == []


def test_regressions_flags_a_larger_drop_and_a_missing_baseline():
    out = regressions({"m": 0.80, "new": 0.9}, {"m": 0.95}, 0.05)
    assert len(out) == 2 and out[0].startswith("m:") and out[1].startswith("new:")


def test_improvement_is_not_a_regression():
    assert regressions({"m": 0.99}, {"m": 0.95}, 0.05) == []


def write_preds(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_cached_macro_f1_scores_the_file(tmp_path):
    p = tmp_path / "m.jsonl"
    write_preds(p, [dict(id=1, gold="A", pred="A"), dict(id=2, gold="B", pred="A")])
    assert cached_macro_f1(p, GOLDEN, ["A", "B"]) == pytest.approx(1 / 3)


def test_cached_macro_f1_rejects_missing_documents_and_edited_gold(tmp_path):
    p = tmp_path / "m.jsonl"
    write_preds(p, [dict(id=1, gold="A", pred="A")])
    with pytest.raises(SystemExit, match="no prediction"):
        cached_macro_f1(p, GOLDEN, ["A", "B"])
    write_preds(p, [dict(id=1, gold="A", pred="A"), dict(id=2, gold="A", pred="A")])
    with pytest.raises(SystemExit, match="gold labels differ"):
        cached_macro_f1(p, GOLDEN, ["A", "B"])


def test_golden_hash_problem(tmp_path):
    g, r = tmp_path / "g.jsonl", tmp_path / "README.md"
    g.write_bytes(b"x")
    import hashlib
    r.write_text(f"SHA-256: `{hashlib.sha256(b'x').hexdigest()}`")
    assert golden_hash_problem(g, r) is None
    g.write_bytes(b"y")
    assert "records" in golden_hash_problem(g, r)
