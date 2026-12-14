from collections import Counter

from eval.golden import class_quotas, near_duplicates, shingles, stratified_sample


def test_shingles_short_text_is_one_shingle():
    assert shingles("Two Words") == {"two words"}
    assert shingles("a b c d e f") == {"a b c d e", "b c d e f"}


def test_near_duplicates_flags_copies_only():
    doc = " ".join(f"word{i}" for i in range(200))
    other = " ".join(f"other{i}" for i in range(200))
    assert near_duplicates([doc + " extra", other], [doc], 0.8) == {0}


def test_class_quotas_respect_minimum_and_total():
    assert class_quotas({"a": 100, "b": 4, "c": 3}, 20, 3) == {"a": 14, "b": 3, "c": 3}


def test_stratified_sample_is_deterministic_and_balanced():
    types = ["a", "b"] * 40
    languages = ["en"] * 40 + ["de"] * 40
    picked = stratified_sample(types, languages, 20, 3)
    assert picked == stratified_sample(types, languages, 20, 3)
    assert len(set(picked)) == 20
    assert Counter(types[i] for i in picked) == {"a": 10, "b": 10}
    assert Counter(languages[i] for i in picked) == {"en": 10, "de": 10}
