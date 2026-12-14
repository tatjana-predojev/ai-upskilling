# Golden set

`golden_v1.jsonl`: 300 documents used to score every classifier. It is frozen; a change means a new
version (`golden_v2.jsonl`).

SHA-256: `9530d1fc45ca2451b2c5ebee9911746aafbad44b3a1f362b5d8190b4e564951b`

Rebuild with `uv run eval/golden.py`.

Fields: `id` (row index in the dataset's `test` split), `language`, `document_type`, `text`. `language`
is the dataset's own value, which calls French `France`.

Source: [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual)
(Apache 2.0).

## Sampling

- Pool: the `test` split, minus the 1,000-document LLM comparison sample.
- Stratified by `document_type`: at least 3 per class, the rest in proportion to class size. All 60
  classes are present, with 4 to 7 documents each.
- Languages are balanced to match their share of the pool: English 60, Dutch 41, German 41,
  Spanish 41, Swedish 41, Italian 39, French 37. There are more type and language combinations (416 in
  `test`) than documents, so individual combinations are not guaranteed.
- Seed 0.

## Deduplication

| Step | Documents |
|---|---|
| `test` split | 5,594 |
| LLM comparison sample removed | -1,000 |
| Exact copies (of an LLM sample document or of another candidate) removed | -3 |
| Near-duplicates of a `train` document removed | -5 |
| Sampling pool | 4,586 |

A near-duplicate has an estimated Jaccard similarity of 0.8 or more on 5-word shingles (lower-cased,
split on whitespace), using MinHash with 128 permutations and LSH lookup. Both are approximate, so
pairs close to the threshold can be missed.

## Limitations

Labels are the dataset's own `document_type`, with **no manual review**. The documents and labels are
synthetic and may be noisy. With 4 to 7 documents per class, per-class scores are very coarse.
