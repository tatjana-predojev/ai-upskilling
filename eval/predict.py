"""Score a model on the golden set, calling it only for documents that have no cached prediction.

    uv run eval/predict.py --model lgbm --n 20

Cache: predictions/<model>_<golden-version>.jsonl. Delete the file to predict again.
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

from datasets import load_dataset

from eval.predictors import ClassicalPredictor, EncoderPredictor, LLMPredictor, Predictor

CLASSICAL = ("lgbm", "logreg")
LLMS = ("qwen", "qwen-sft", "qwen-grpo", "openai")
DATASET = "gretelai/synthetic_pii_finance_multilingual"
LLM_SAMPLE_SIZE = 1000  # test.shuffle(seed=0).select(range(1000)); id = position, as in client_classifier.py


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_cached(name: str, make: Callable[[], Predictor], docs: list[dict],
               path: Path) -> tuple[int, list[str]]:
    """Predict the docs missing from the cache and append them.

    Returns how many were added and the errors of the failed ones, which are not cached.
    """
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    todo = [d for d in docs if d["id"] not in done]
    if not todo:
        return 0, []
    predictions = make().predict([d["text"] for d in todo])
    run_id = time.strftime("%Y%m%d-%H%M%S")  # wall time is only meaningful within one run
    records = [
        dict(id=d["id"], model=name, gold=d["document_type"], pred=p.label,
             correct=p.label == d["document_type"], confidence=p.confidence,
             started_at=p.started_at, latency_s=p.latency_s, prompt_tokens=p.prompt_tokens,
             completion_tokens=p.completion_tokens, gpu_s=p.gpu_s,
             confidence_calibrated=p.confidence_calibrated, error=None, run_id=run_id)
        for d, p in zip(todo, predictions, strict=True) if p.error is None
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    return len(records), [p.error for p in predictions if p.error is not None]


def llm_sample() -> tuple[list[dict], list[str]]:
    """The 1,000-document comparison sample as docs (id = position) and the full label list."""
    test = load_dataset(DATASET, split="test")
    sample = test.shuffle(seed=0).select(range(LLM_SAMPLE_SIZE))
    docs = [dict(id=i, text=t, document_type=y)
            for i, (t, y) in enumerate(zip(sample["generated_text"], sample["document_type"]))]
    return docs, sorted(set(test["document_type"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=CLASSICAL + LLMS + ("encoder",))
    ap.add_argument("--sample", choices=["golden", "llm"], default="golden",
                    help="golden: the golden set (default); llm: the 1,000-document LLM comparison sample")
    ap.add_argument("--n", type=int, help="only the first n golden documents (default: all)")
    ap.add_argument("--golden", type=Path, default=Path("data/golden_v1.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("predictions"))
    args = ap.parse_args()

    if args.sample == "llm":
        all_docs, labels = llm_sample()
        tag = "llm1000"
    else:
        all_docs = read_jsonl(args.golden)
        labels = sorted({d["document_type"] for d in all_docs})  # all classes, whatever --n is
        tag = args.golden.stem
    docs = all_docs[:args.n]
    path = args.out / f"{args.model}_{tag}.jsonl"

    def make() -> Predictor:
        if args.model in CLASSICAL:
            return ClassicalPredictor(args.model)
        if args.model == "encoder":
            return EncoderPredictor()
        return LLMPredictor(args.model, labels)

    added, errors = run_cached(args.model, make, docs, path)
    print(f"{args.model}: {added} new, {len(docs) - added - len(errors)} already cached, "
          f"{len(errors)} failed -> {path}")
    for error in sorted(set(errors))[:5]:
        print(f"  {error}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
