import argparse
import asyncio
import json
import math
import os
import statistics
import time
from pathlib import Path

import httpx
import litellm
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()
VLLM_URL = "https://tatjana-predojev--doc-router-vllm-server.us-east.modal.direct"
MODELS = {
    "qwen": dict(model="hosted_vllm/qwen", api_base=f"{VLLM_URL}/v1",
                 api_key=os.getenv("MODAL_PROXY_TOKEN")),  # sent as "Authorization: Bearer <key>"
    # the LoRA adapter of training/llm_sft_modal.py, served by the same vLLM server
    "qwen-sft": dict(model="hosted_vllm/qwen-sft", api_base=f"{VLLM_URL}/v1",
                     api_key=os.getenv("MODAL_PROXY_TOKEN")),
    # qwen-sft plus the GRPO LoRA, stacked into one rank-32 adapter (training/llm_grpo_modal.py)
    "qwen-grpo": dict(model="hosted_vllm/qwen-grpo", api_base=f"{VLLM_URL}/v1",
                      api_key=os.getenv("MODAL_PROXY_TOKEN")),
    "openai": dict(model="openai/gpt-4.1-mini"),
}


def is_self_hosted(which: str) -> bool:
    """True for the models on the Modal vLLM server: qwen and the fine-tuned qwen-* adapters."""
    return which == "qwen" or which.startswith("qwen-")


def wait_until_healthy(timeout_s: float = 30 * 60, interval_s: float = 5) -> float:
    """Block until the vLLM server answers GET /health with 200; return seconds waited.

    Covers the container cold start so it never lands in the load-test numbers.
    """
    url = f"{VLLM_URL}/health"
    headers = {"Authorization": f"Bearer {MODELS['qwen']['api_key']}"}
    t0 = time.perf_counter()
    while True:
        try:
            if httpx.get(url, headers=headers, timeout=10).status_code == 200:
                return time.perf_counter() - t0
            status = "not ready"
        except httpx.HTTPError as e:
            status = type(e).__name__
        waited = time.perf_counter() - t0
        if waited > timeout_s:
            raise TimeoutError(f"{url} not healthy after {waited:.0f}s (last: {status})")
        print(f"  waiting for server ({status}), {waited:.0f}s elapsed...", flush=True)
        time.sleep(interval_s)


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


def messages(doc: str, labels: list[str]) -> list[dict]:
    """The classification prompt; long documents are cut to 12,000 characters."""
    system = ("Classify the financial document into exactly one of these types.\n"
              + "\n".join(labels))
    return [{"role": "system", "content": system}, {"role": "user", "content": doc[:12000]}]


def label_confidence(content: str, label: str, tokens: list[tuple[str, float]]) -> float | None:
    """exp(sum of log-probabilities of the tokens that overlap the label value).

    content is the model's JSON answer and tokens its (text, logprob) pairs. Tokens may continue past
    the answer (vLLM includes the end-of-turn token). None if they don't match.
    """
    if not "".join(t for t, _ in tokens).startswith(content):
        return None
    value = json.dumps(label, ensure_ascii=False)[1:-1]
    start = content.find(value, content.find('"label"') + len('"label"'))
    if start < 0:
        return None
    end = start + len(value)
    total, pos = 0.0, 0
    for text, logprob in tokens:
        if pos < end and pos + len(text) > start:
            total += logprob
        pos += len(text)
    return min(1.0, math.exp(total))


async def classify(idx: int, doc: str, gold: str, labels: list[str], which: str) -> dict:
    rec = dict(id=idx, model=which, gold=gold, pred=None, correct=False,
               started_at=time.time(), latency_s=None, prompt_tokens=None, completion_tokens=None, error=None)
    t0 = time.perf_counter()
    rec["started_at"] = time.time()
    try:
        r = await litellm.acompletion(
            **MODELS[which],
            messages=messages(doc, labels),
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


async def run(which: str, sample, labels: list[str], concurrency: int) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    # untimed warmup request, so first-request overhead is not part of the metrics
    await classify(-1, sample["generated_text"][0], sample["document_type"][0], labels, which)

    async def one(i, doc, gold):
        async with sem:
            return await classify(i, doc, gold, labels, which)

    recs = await asyncio.gather(*(
        one(i, d, y) for i, (d, y) in enumerate(zip(sample["generated_text"], sample["document_type"]))
    ))
    return list(recs)


def summarize(recs: list[dict]) -> None:
    which = recs[0]["model"]
    ok = [r for r in recs if r["error"] is None]
    lat = sorted(r["latency_s"] for r in ok)
    acc = sum(r["correct"] for r in recs) / len(recs)
    p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else float("nan")
    line = (f"{which}: n={len(recs)} accuracy={acc:.1%} errors={len(recs) - len(ok)} "
            f"latency p50={statistics.median(lat) if lat else float('nan'):.2f}s p95={p(0.95):.2f}s")
    if all(r.get("started_at") for r in recs):  # files from older runs have no timestamps
        seconds = max(r["started_at"] + r["latency_s"] for r in recs) - min(r["started_at"] for r in recs)
        line += f" seconds={seconds:.1f} req/s={len(recs) / seconds:.2f}"
    print(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen", "openai"], choices=list(MODELS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("predictions"))
    ap.add_argument("--summarize", nargs="+", type=Path, metavar="JSONL",
                    help="only print the summary of saved prediction files, without running anything")
    args = ap.parse_args()
    if args.summarize:
        for path in args.summarize:
            print(path.name)
            summarize([json.loads(line) for line in path.read_text().splitlines()])
        return
    if any(map(is_self_hosted, args.models)) and not os.getenv("MODAL_PROXY_TOKEN"):
        ap.error("MODAL_PROXY_TOKEN (Modal proxy token) is not set in .env")

    ds = load_dataset("gretelai/synthetic_pii_finance_multilingual", split="test")
    labels = sorted(set(ds["document_type"]))
    sample = ds.shuffle(seed=0).select(range(args.n))
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    for which in args.models:
        if is_self_hosted(which):
            print(f"{which}: server healthy after {wait_until_healthy():.0f}s (cold start, excluded from metrics)")
        recs = asyncio.run(run(which, sample, labels, args.concurrency))
        path = args.out / f"{which}_{stamp}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in recs))
        summarize(recs)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()