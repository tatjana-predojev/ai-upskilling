"""Count the router's traces in Langfuse and show what the escalated ones carry.

    uv run router/check_traces.py --since 2026-12-21T18:00:00Z

Uses Langfuse v4's observations API (the v3 traces endpoints are off in v4). Reads LANGFUSE_PUBLIC_KEY and
LANGFUSE_SECRET_KEY from .env. Prints ids, model names, token counts and costs: no document text exists in them.
"""
import argparse
import json
import os
import time

import httpx
from dotenv import load_dotenv

FIELDS = "core,basic,time,model,usage,metrics,metadata"


def fetch(url: str, auth: tuple[str, str], since: str, limit: int = 1000) -> list[dict]:
    out, cursor = [], None
    while True:
        params = {"limit": limit, "fromStartTime": since, "fields": FIELDS}
        if cursor:
            params["cursor"] = cursor
        r = httpx.get(f"{url}/api/public/v2/observations", auth=auth, params=params, timeout=60)
        r.raise_for_status()
        body = r.json()
        out += body["data"]
        cursor = body.get("meta", {}).get("cursor")
        if not cursor:
            return out


def summarize(observations: list[dict]) -> dict:
    """Traces (by root `route` span), and for the escalated ones the `llm` generation's model, tokens and cost."""
    roots = {o["traceId"]: o for o in observations if o["name"] == "route" and not o.get("parentObservationId")}
    llm = {o["traceId"]: o for o in observations if o["name"] == "llm"}
    escalated = [t for t in roots if t in llm]
    return dict(
        traces=len(roots),
        distinct_doc_ids=len({o["metadata"].get("attributes.doc.id") for o in roots.values()}),
        escalated=len(escalated),
        escalated_with_model_tokens_cost=sum(
            1 for t in escalated
            if llm[t].get("model") and (llm[t].get("inputUsage") or 0) > 0 and (llm[t].get("totalCost") or 0) > 0),
        spans_per_trace=sorted({sum(1 for o in observations if o["traceId"] == t) for t in roots}),
        escalated_examples=[dict(trace_id=t, model=llm[t].get("model"), input_tokens=llm[t].get("inputUsage"),
                                 output_tokens=llm[t].get("outputUsage"), cost_usd=llm[t].get("totalCost"),
                                 latency_s=llm[t].get("latency")) for t in escalated[:3]],
    )


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", required=True, help="ISO time, e.g. 2026-12-21T18:00:00Z: only spans after it")
    ap.add_argument("--url", default="http://localhost:3000")
    ap.add_argument("--wait", type=float, default=20, help="seconds to wait first, for Langfuse's ingestion")
    args = ap.parse_args()
    time.sleep(args.wait)
    auth = (os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"])
    print(json.dumps(summarize(fetch(args.url, auth, args.since)), indent=1))


if __name__ == "__main__":
    main()
