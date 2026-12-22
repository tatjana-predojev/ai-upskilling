"""The human review queue: list, show, label, stats and export.

    uv run review/cli.py stats
    uv run review/cli.py list --status open --reason abstain
    uv run review/cli.py show 12                    # prints the document text, for a reviewer
    uv run review/cli.py label 12 "Loan Agreement"
    uv run review/cli.py export --simulate          # label open items with the dataset's label, then write
                                                    # data/feedback_v1.jsonl
    uv run review/cli.py ingest-replay --log logs/monitoring_requests.jsonl   # queue a Step 4 replay's items

The queue is `review/queue.sqlite` (git-ignored, the only place text is stored). `list`, `stats` and
`export` print no text to the terminal; `show` does. `--simulate` stands in for a human reviewer, because
this project has no manual labelling: it reads the label of the dataset row named in the request id
(`<scenario>-<test row>` or `<test row>`), after checking that the queued text is that row's text. Noisy
replay documents are a corrupted copy, so they are matched by id alone.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from router.review import LABELLED, OPEN, ReviewQueue, review_reason  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "review" / "queue.sqlite"
FEEDBACK = ROOT / "data" / "feedback_v1.jsonl"
DATASET = "gretelai/synthetic_pii_finance_multilingual"
NOISY = "noisy"


def row_of(request_id: str) -> tuple[str, int] | None:
    """(scenario, test row) from `<scenario>-<row>` or `<row>`; None for any other id."""
    scenario, _, tail = str(request_id).rpartition("-")
    return (scenario, int(tail)) if tail.isdigit() else None


def simulated_label(item: dict, test) -> str | None:
    """The dataset's label for the row in the item's request id, or None when it cannot be trusted."""
    parsed = row_of(item["request_id"])
    if parsed is None or parsed[1] >= len(test):
        return None
    scenario, row = parsed
    if scenario != NOISY and hashlib.sha256(test[row]["generated_text"].encode()).hexdigest() != item["sha256"]:
        return None
    return test[row]["document_type"]


def feedback_record(item: dict) -> dict:
    """One labelled item in the encoder's training format (the dataset's column names) plus provenance."""
    return dict(generated_text=item["text"], document_type=item["human_label"], request_id=item["request_id"],
                sha256=item["sha256"], reason=item["reason"], labelled_by=item["labelled_by"])


def export(queue: ReviewQueue, out: Path, force: bool = False) -> int:
    """Write the labelled items to `out`. Refuses to overwrite: a new feedback set is a new version."""
    if out.exists() and not force:
        raise SystemExit(f"{out} exists: a feedback set is versioned, write a new file (or pass --force)")
    items = [queue.get(i["id"]) for i in queue.items(status=LABELLED)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(feedback_record(i)) + "\n" for i in items if i))
    return len(items)


def simulate(queue: ReviewQueue, test=None) -> tuple[int, int]:
    """Label every open item with the dataset's label. Returns (labelled, skipped)."""
    if test is None:
        from datasets import load_dataset
        test = load_dataset(DATASET, split="test")
    done = skipped = 0
    for item in queue.items(status=OPEN):
        label = simulated_label(item, test)
        if label is None:
            skipped += 1
            continue
        queue.label(item["id"], label, "simulated")
        done += 1
    return done, skipped


def ingest_replay(queue: ReviewQueue, log: Path, n: int, language: str) -> dict:
    """Queue what the router would have queued during a `monitoring/replay.py` run, from its request log.

    The replay is deterministic, so the documents are rebuilt from the dataset and each one is checked
    against the log's SHA-256. Items already in the queue are left alone.
    """
    from monitoring.replay import SCENARIOS, build_docs, load_pool, plan_scenarios
    test, pool = load_pool()
    plan = plan_scenarios(pool, n, language)
    texts = {d["id"]: d["text"] for s in SCENARIOS for d in build_docs(test, plan[s], s)}
    last = {}
    for line in log.read_text().splitlines():
        r = json.loads(line)
        last[r["id"]] = r  # a later record for the same id wins
    added = mismatched = 0
    for r in last.values():
        reason = review_reason(r["decision"], r["encoder_label"], r["llm_label"]) if r["encoder_label"] else None
        if not reason or r["id"] not in texts:
            continue
        text = texts[r["id"]]
        if hashlib.sha256(text.encode()).hexdigest() != r["sha256"]:
            mismatched += 1
            continue
        added += queue.add(request_id=r["id"], sha256=r["sha256"], reason=reason, decision=r["decision"],
                           encoder_label=r["encoder_label"], encoder_conf=r["encoder_conf"],
                           llm_label=r["llm_label"], llm_conf=r["llm_conf"], text=text, ts=r["ts"])
    return dict(added=added, hash_mismatch=mismatched)


def print_stats(s: dict) -> None:
    print(f"items {s['total']}  open {s['open']}  labelled {s['labelled']}")
    for title, key in (("by decision", "by_decision"), ("by reason", "by_reason"),
                       ("by queue (the encoder's guess)", "by_queue"), ("labelled by", "by_labeller")):
        print(f"\n{title}")
        for k, v in s[key].items():
            print(f"  {k:<28}{v:>5}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=DB)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="items without their text")
    ls.add_argument("--status", choices=[OPEN, LABELLED])
    ls.add_argument("--reason", choices=["abstain", "disagree"])
    ls.add_argument("--limit", type=int, default=50)
    sub.add_parser("show", help="print one item's text").add_argument("id", type=int)
    lb = sub.add_parser("label", help="record the right document type")
    lb.add_argument("id", type=int)
    lb.add_argument("type")
    sub.add_parser("stats")
    ex = sub.add_parser("export", help="write the labelled items as a feedback file")
    ex.add_argument("--out", type=Path, default=FEEDBACK)
    ex.add_argument("--simulate", action="store_true", help="first label open items with the dataset's own label")
    ex.add_argument("--force", action="store_true")
    ig = sub.add_parser("ingest-replay")
    ig.add_argument("--log", type=Path, required=True)
    ig.add_argument("--n", type=int, default=500, help="documents per scenario, as in the replay")
    ig.add_argument("--language", default="German", help="the replay's language_shift language")
    args = ap.parse_args()
    queue = ReviewQueue(args.db)
    if args.cmd == "list":
        for r in queue.items(args.status, args.reason, args.limit):
            llm = f"{r['llm_label']} {r['llm_conf']:.2f}" if r["llm_label"] else "-"
            print(f"{r['id']:>5} {r['status']:<9} {r['reason']:<8} enc {r['encoder_label']} {r['encoder_conf']:.2f}  "
                  f"llm {llm}  {r['chars']} chars  {r['human_label'] or ''}")
    elif args.cmd == "show":
        item = queue.get(args.id)
        if item is None:
            raise SystemExit(f"no item {args.id}")
        print(item.pop("text"), "\n---", json.dumps(item, indent=1))
    elif args.cmd == "label":
        try:
            queue.label(args.id, args.type, "human")
        except ValueError as e:
            raise SystemExit(str(e)) from None
    elif args.cmd == "stats":
        print_stats(queue.stats())
    elif args.cmd == "export":
        if args.simulate:
            done, skipped = simulate(queue)
            print(f"simulated labels: {done}, skipped (id or text does not match the dataset): {skipped}")
        print(f"exported {export(queue, args.out, args.force)} labelled items to {args.out}")
    elif args.cmd == "ingest-replay":
        print(json.dumps(ingest_replay(queue, args.log, args.n, args.language)))


if __name__ == "__main__":
    main()
