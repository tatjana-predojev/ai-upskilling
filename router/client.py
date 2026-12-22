"""Send documents to the router and summarize, or check a server log against the cached predictions.

    uv run router/client.py --url http://127.0.0.1:8000 --set golden --n 300 --concurrency 8
    uv run router/client.py --url https://<workspace>--doc-router-api-router-web.us-east.modal.run --set golden
    uv run router/client.py --parity logs/requests.jsonl      # after a golden run; no network

Document ids sent are the golden set's dataset ids (or sample positions), so the server's request log
can be joined to `predictions/*_golden_v1.jsonl`. Nothing here prints or saves document text.
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.cascade import load_aligned, simulate  # noqa: E402
from router.policy import T_ENCODER, T_LLM, TRUST_AGREEMENT  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data" / "golden_v1.jsonl"


def auth_headers(token: str | None) -> dict[str, str]:
    """Modal proxy auth: `wk-<id>.ws-<secret>` is sent as Modal-Key / Modal-Secret (and as a Bearer token)."""
    if not token:
        return {}
    key, _, secret = token.partition(".")
    return {"Authorization": f"Bearer {token}", "Modal-Key": key, "Modal-Secret": secret}


def uncertain_first(docs: list[dict], confidence: dict[int, float], threshold: float) -> list[dict]:
    """Documents whose cached encoder confidence is below the threshold first, the rest in their order."""
    return sorted(docs, key=lambda d: confidence[d["id"]] >= threshold)


def load_docs(which: str, n: int, escalating: bool = False) -> list[dict]:
    if which == "golden":
        docs = [json.loads(line) for line in GOLDEN.read_text().splitlines()]
        if escalating:  # so a small replay contains the documents that will be escalated
            conf = {r["id"]: r["confidence_calibrated"] for r in load_aligned("encoder", "golden_v1")}
            docs = uncertain_first(docs, conf, T_ENCODER)
        return [dict(id=str(d["id"]), text=d["text"]) for d in docs[:n]]
    from datasets import load_dataset
    ds = load_dataset("gretelai/synthetic_pii_finance_multilingual", split="test").shuffle(seed=0).select(range(n))
    return [dict(id=str(i), text=t) for i, t in enumerate(ds["generated_text"])]


async def send_all(url: str, docs: list[dict], concurrency: int, headers: dict, warmup: bool = True) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=120) as client:
        async def one(d: dict) -> dict:
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post("/route", json=d)
                    body = r.json() if r.status_code == 200 else {}
                    return dict(id=d["id"], status=r.status_code, wall_s=time.perf_counter() - t0, **body)
                except httpx.HTTPError as e:
                    return dict(id=d["id"], status=0, wall_s=time.perf_counter() - t0, error=type(e).__name__)

        if warmup:
            await one(docs[0])  # untimed warmup (cold start, model load); the same document is sent again below
        return list(await asyncio.gather(*(one(d) for d in docs)))


def summarize(recs: list[dict]) -> dict:
    ok = [r for r in recs if r["status"] == 200]
    wall = np.array([r["wall_s"] for r in ok]) * 1000
    server = np.array([r["latency_ms"] for r in ok])
    decisions = {k: sum(r["decision"] == k for r in ok) for k in ("route", "route_llm", "abstain")}
    return dict(n=len(recs), ok=len(ok), decisions=decisions,
                p50_ms=float(np.percentile(wall, 50)), p95_ms=float(np.percentile(wall, 95)),
                server_p50_ms=float(np.percentile(server, 50)), server_p95_ms=float(np.percentile(server, 95)),
                usd_per_1k=float(np.mean([r["cost_usd"] for r in ok]) * 1000))


def parity(log: list[dict]) -> dict:
    """Encoder labels against predictions/encoder_golden_v1.jsonl, decisions against the Step 1 simulation.

    The simulation pairs the cached encoder and qwen-sft answers. The encoder stage should agree almost
    exactly (CPU fp32 against GPU bf16); the LLM stage can differ a little (new server run).
    """
    enc = {r["id"]: r for r in load_aligned("encoder", "golden_v1")}
    llm = {r["id"]: r for r in load_aligned("qwen-sft", "golden_v1")}
    served = {}
    for r in log:
        if r["error"] != "TimeoutError":
            served[int(r["id"])] = r  # a later record for the same id wins (the warmup repeats one document)
    ids = sorted(served)
    sim = dict(zip(ids, simulate([enc[i] for i in ids], [llm[i] for i in ids], T_ENCODER, T_LLM, TRUST_AGREEMENT),
                   strict=True))
    label_match = sum(served[i]["encoder_label"] == enc[i]["pred"] for i in ids)
    decision_match = sum(served[i]["decision"] == sim[i].route and served[i]["label"] == sim[i].label for i in ids)
    escalated = sum(sim[i].escalated for i in ids)
    return dict(n=len(ids), encoder_label_match=label_match / len(ids), decision_match=decision_match / len(ids),
                simulated_escalations=escalated, served_escalations=sum(served[i]["llm_label"] is not None for i in ids))


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--set", choices=["golden", "sample"], default="golden")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "predictions")
    ap.add_argument("--escalating", action="store_true",
                    help="golden only: start with the documents the cached encoder is unsure about, so they get escalated")
    ap.add_argument("--no-warmup", action="store_true",
                    help="do not send the first document twice (a local router is warm; keeps one trace per document)")
    ap.add_argument("--parity", type=Path, metavar="LOG", help="compare a server request log with the cached predictions")
    args = ap.parse_args()
    if args.parity:
        print(json.dumps(parity([json.loads(line) for line in args.parity.read_text().splitlines()]), indent=1))
        return
    recs = asyncio.run(send_all(args.url, load_docs(args.set, args.n, args.escalating), args.concurrency,
                                auth_headers(os.getenv("MODAL_PROXY_TOKEN") if "modal" in args.url else None),
                                warmup=not args.no_warmup))
    args.out.mkdir(exist_ok=True)
    path = args.out / f"router_{args.set}_c{args.concurrency}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(json.dumps(summarize(recs), indent=1), f"\nsaved {path}")


if __name__ == "__main__":
    main()
