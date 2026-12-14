"""Build the frozen golden set: a stratified sample of the test split, deduplicated against train."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from datasets import Dataset, load_dataset
from datasketch import MinHash, MinHashLSH

DATASET = "gretelai/synthetic_pii_finance_multilingual"
SEED = 0
LLM_SAMPLE_SIZE = 1000
NUM_PERM = 128


def shingles(text: str, k: int = 5) -> set[str]:
    """Lower-cased k-word shingles; a text shorter than k words is a single shingle."""
    words = text.lower().split()
    return {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def minhashes(texts: list[str]) -> list[MinHash]:
    batches = [[s.encode() for s in shingles(t)] for t in texts]
    return MinHash.bulk(batches, num_perm=NUM_PERM, seed=SEED)


def near_duplicates(candidates: list[str], reference: list[str], threshold: float) -> set[int]:
    """Positions of candidates whose estimated Jaccard with any reference text is >= threshold."""
    ref = minhashes(reference)
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    with lsh.insertion_session() as session:
        for i, m in enumerate(ref):
            session.insert(i, m)
    # LSH only proposes matches, so confirm each against the estimated similarity
    return {i for i, m in enumerate(minhashes(candidates))
            if any(m.jaccard(ref[j]) >= threshold for j in lsh.query(m))}


def class_quotas(available: dict[str, int], n: int, min_per_class: int) -> dict[str, int]:
    """min_per_class for every class, the remaining slots proportional to class size."""
    quotas = {c: min_per_class for c in available}
    spare = {c: available[c] - min_per_class for c in available}
    rest = n - sum(quotas.values())
    if rest < 0 or any(s < 0 for s in spare.values()) or rest > sum(spare.values()):
        raise ValueError(f"cannot draw {n} documents with at least {min_per_class} per class")
    shares = {c: rest * spare[c] / max(1, sum(spare.values())) for c in available}
    for c in available:
        quotas[c] += int(shares[c])
    leftover = n - sum(quotas.values())
    for c in sorted(available, key=lambda c: (int(shares[c]) - shares[c], c))[:leftover]:
        quotas[c] += 1
    return quotas


def stratified_sample(types: list[str], languages: list[str], n: int, min_per_class: int,
                      seed: int = SEED) -> list[int]:
    """Positions of n documents, stratified by type (quotas) and language (proportional)."""
    rng = random.Random(seed)
    cells: dict[str, dict[str, list[int]]] = {}
    for i, (t, lang) in enumerate(zip(types, languages)):
        cells.setdefault(t, {}).setdefault(lang, []).append(i)
    for t in sorted(cells):
        for lang in sorted(cells[t]):
            rng.shuffle(cells[t][lang])

    quotas = class_quotas(dict(Counter(types)), n, min_per_class)
    target = {lang: n * c / len(languages) for lang, c in Counter(languages).items()}
    # one slot per type per round, so no type takes all of a language early
    slots = [(r, rng.random(), t) for t in sorted(quotas) for r in range(quotas[t])]
    picked: list[int] = []
    in_type: Counter = Counter()
    total: Counter = Counter()
    for _, _, t in sorted(slots):
        # fewest picks of this language within the type first, then the largest overall deficit
        lang = min((lang for lang in sorted(cells[t]) if cells[t][lang]),
                   key=lambda lang: (in_type[t, lang], total[lang] - target[lang]))
        picked.append(cells[t][lang].pop())
        in_type[t, lang] += 1
        total[lang] += 1
    return sorted(picked)


def candidate_rows(test: Dataset) -> tuple[list[int], int]:
    """Test rows outside the LLM sample, and how many more were dropped as exact copies of one."""
    shuffled = test.add_column("row", list(range(len(test)))).shuffle(seed=SEED)
    llm = shuffled.select(range(LLM_SAMPLE_SIZE))
    used_rows, seen = set(llm["row"]), set(llm["generated_text"])
    rows, copies = [], 0
    for row, text in enumerate(test["generated_text"]):
        if row in used_rows:
            continue
        if text in seen:
            copies += 1
            continue
        seen.add(text)
        rows.append(row)
    return rows, copies


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--min-per-class", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.8, help="Jaccard similarity of a near-duplicate")
    ap.add_argument("--out", type=Path, default=Path("data/golden_v1.jsonl"))
    args = ap.parse_args()

    test = load_dataset(DATASET, split="test")
    train = load_dataset(DATASET, split="train")
    rows, copies = candidate_rows(test)
    texts = test["generated_text"]
    dups = near_duplicates([texts[r] for r in rows], list(train["generated_text"]), args.threshold)
    kept = [r for i, r in enumerate(rows) if i not in dups]

    types, languages = test["document_type"], test["language"]
    picked = stratified_sample([types[r] for r in kept], [languages[r] for r in kept],
                               args.n, args.min_per_class)
    records = [dict(id=r, language=languages[r], document_type=types[r], text=texts[r])
               for r in (kept[i] for i in picked)]
    data = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)

    print(f"test={len(test)} llm_sample={LLM_SAMPLE_SIZE} exact_copies={copies} "
          f"near_duplicates={len(dups)} candidates={len(kept)}")
    per_class = Counter(r["document_type"] for r in records)
    print(f"sampled={len(records)} classes={len(per_class)} "
          f"per_class={min(per_class.values())}-{max(per_class.values())}")
    print("languages:", dict(sorted(Counter(r["language"] for r in records).items())))
    print(f"saved {args.out}\nsha256={hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
