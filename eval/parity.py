"""Parity check: does the vLLM server give qwen-sft (or qwen-grpo) the labels of the training-time greedy decoding?

    uv run modal volume get qwen-models qwen-sft/val_predictions.jsonl predictions/qwen-sft_val_train.jsonl
    uv run eval/parity.py            # the first 500 documents
    uv run modal volume get qwen-models qwen-grpo/val_predictions.jsonl predictions/qwen-grpo_val_train.jsonl
    uv run eval/parity.py --model qwen-grpo --val-predictions predictions/qwen-grpo_val_train.jsonl

The file holds the raw greedy answers of training/llm_sft_modal.py on held-out train documents. Here
the first n of them (500 by default) are sent to the server with the harness prompt and schema. Only the labels are
compared: the server's schema changes the whitespace of the JSON, not the label.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from serving.client_classifier import classify
from training.llm_data import load_split, parse_answer

THRESHOLD = 0.97  # docs/phase3.md, step 3: lowered from 98%; 50 documents were too few (1 = 2 points)


def agreement(train_answers: list[str], served: list[str | None], labels: list[str]) -> dict:
    """Share of documents where the served label equals the training-time label.

    A training-time answer that is invalid JSON has no label, so it never agrees.
    """
    trained = [parse_answer(a, labels) for a in train_answers]
    same = [t is not None and t == s for t, s in zip(trained, served, strict=True)]
    return dict(n=len(same), agreement=sum(same) / len(same),
                differences=[dict(index=i, trained=t, served=s)
                             for i, (t, s, ok) in enumerate(zip(trained, served, same)) if not ok])


async def serve_all(texts: list[str], gold: list[str], labels: list[str], model: str,
                    concurrency: int) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    async def one(i: int) -> dict:
        async with sem:
            return await classify(i, texts[i], gold[i], labels, model)

    return list(await asyncio.gather(*(one(i) for i in range(len(texts)))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-predictions", type=Path, default=Path("predictions/qwen-sft_val_train.jsonl"))
    ap.add_argument("--model", default="qwen-sft")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    from serving.client_classifier import wait_until_healthy

    rows = [json.loads(line) for line in args.val_predictions.read_text(encoding="utf-8").splitlines()][:args.n]
    data = load_split()  # the training run's validation documents: positions index data["texts"]
    labels = data["labels"]
    texts = [data["texts"][r["pos"]] for r in rows]
    assert [data["types"][r["pos"]] for r in rows] == [r["gold"] for r in rows], "validation split changed"
    print(f"server healthy after {wait_until_healthy():.0f}s")
    recs = asyncio.run(serve_all(texts, [r["gold"] for r in rows], labels, args.model, args.concurrency))
    errors = [r["error"] for r in recs if r["error"]]
    for e in sorted(set(errors))[:3]:
        print("error:", e)
    result = agreement([r["raw"] for r in rows], [r["pred"] for r in recs], labels)
    print(f"{args.model}: {result['agreement']:.1%} of {result['n']} documents get the same label as in "
          f"training (need {THRESHOLD:.0%}); {len(errors)} request errors")
    for d in result["differences"]:
        r = rows[d["index"]]
        print(f"  doc {r['pos']}: gold={r['gold']!r} trained={d['trained']!r} served={d['served']!r} "
              f"raw={r['raw']!r}")
    return 0 if result["agreement"] >= THRESHOLD and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
