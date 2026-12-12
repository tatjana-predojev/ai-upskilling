import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import litellm
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()

VLLM_URL = "https://tatjana-predojev--doc-router-vllm-server-dev.us-east.modal.direct/v1"
MODELS = {
    "qwen": dict(model="hosted_vllm/qwen", api_base=VLLM_URL,
                 api_key=os.environ["MODAL_PROXY_TOKEN"]),  # sent as "Authorization: Bearer <key>"
    "openai": dict(model="openai/gpt-4.1-mini"),
}


def response_format(labels: list[str]) -> dict:
    """JSON schema that restricts the answer to one of the labels (enforced server-side)."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "classification",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"label": {"type": "string", "enum": labels}},
                "required": ["label"],
                "additionalProperties": False,
            },
        },
    }


async def classify(idx: int, doc: str, gold: str, labels: list[str], which: str) -> dict:
    system = ("Classify the financial document into exactly one of these types.\n"
              + "\n".join(labels))
    rec = dict(id=idx, model=which, gold=gold, pred=None, correct=False,
               latency_s=None, prompt_tokens=None, completion_tokens=None, error=None)
    t0 = time.perf_counter()
    try:
        r = await litellm.acompletion(
            **MODELS[which],
            messages=[{"role": "system", "content": system}, {"role": "user", "content": doc[:12000]}],
            temperature=0, max_tokens=50,
            response_format=response_format(labels),
        )
        rec["pred"] = json.loads(r.choices[0].message.content)["label"]
        rec["correct"] = rec["pred"] == gold
        rec["prompt_tokens"] = r.usage.prompt_tokens
        rec["completion_tokens"] = r.usage.completion_tokens
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["latency_s"] = time.perf_counter() - t0
    return rec


async def run(which: str, sample, labels: list[str], concurrency: int) -> tuple[list[dict], float]:
    sem = asyncio.Semaphore(concurrency)


    async def one(i, doc, gold):
        async with sem:
            return await classify(i, doc, gold, labels, which)

    t0 = time.perf_counter()
    recs = await asyncio.gather(*(
        one(i, d, y) for i, (d, y) in enumerate(zip(sample["generated_text"], sample["document_type"]))
    ))
    return list(recs), time.perf_counter() - t0


def summarize(which: str, recs: list[dict], seconds: float) -> None:
    ok = [r for r in recs if r["error"] is None]
    lat = sorted(r["latency_s"] for r in ok)
    acc = sum(r["correct"] for r in recs) / len(recs)
    p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else float("nan")
    print(f"{which}: accuracy={acc:.1%} errors={len(recs) - len(ok)} seconds={seconds:.1f} "
          f"req/s={len(recs) / seconds:.2f} "
          f"latency p50={statistics.median(lat) if lat else float('nan'):.2f}s p95={p(0.95):.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("predictions"))
    args = ap.parse_args()
    if "qwen" in args.models and not os.getenv("api_key"):
        ap.error("api_key (Modal proxy token) is not set in .env")

    ds = load_dataset("gretelai/synthetic_pii_finance_multilingual", split="test")
    labels = sorted(set(ds["document_type"]))
    sample = ds.shuffle(seed=0).select(range(args.n))
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    for which in args.models:
        recs, seconds = asyncio.run(run(which, sample, labels, args.concurrency))
        path = args.out / f"{which}_{stamp}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in recs))
        summarize(which, recs, seconds)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()