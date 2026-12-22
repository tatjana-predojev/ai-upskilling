"""Send simulated traffic to the router, in four scenarios, so `monitoring/report.py` can look for drift.

    uv run monitoring/replay.py --dry-run                       # the plan only: no model, no network
    uv run monitoring/replay.py --url http://127.0.0.1:8000     # local router; --url <modal url> for Modal

Documents are `test` rows outside the golden set and the LLM sample, and no document is used twice
across scenarios. Request ids are `<scenario>-<test row>`, which is how the report finds each window in
the router's request log. Nothing here prints or saves document text.

- baseline: a random draw from the pool (the test distribution).
- class_shift: five classes, one from each of the five largest queues, make up half the traffic.
- language_shift: one language only (a minority language, so the mix really changes). If the pool has
  fewer than `--n` documents in it, all of them are sent.
- noisy: the text cut to its first 20% and OCR-like corruption: look-alike substitutions and dropped
  characters.
"""
import argparse
import asyncio
import json
import os
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.golden import candidate_rows  # noqa: E402
from router.client import auth_headers, send_all, summarize  # noqa: E402
from router.policy import queue_for  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data" / "golden_v1.jsonl"
SCENARIOS = ("baseline", "class_shift", "language_shift", "noisy")
SEED = 0
KEEP = 0.2  # share of the text kept in the noisy scenario
# OCR-style look-alikes; each character found is replaced with this probability.
CONFUSIONS = {"0": "O", "O": "0", "1": "l", "l": "1", "I": "l", "5": "S", "S": "5", "8": "B", "B": "8",
              "m": "rn", "e": "c", "c": "e", "a": "o", "o": "a", "u": "v", "v": "u"}
P_SUBSTITUTE = 0.15
P_DROP = 0.03


def corrupt(text: str, rng: random.Random, keep: float = KEEP) -> str:
    """The first `keep` of the text with OCR-like errors: look-alike substitutions and dropped characters."""
    out = []
    for ch in text[: max(1, int(len(text) * keep))]:
        r = rng.random()
        if ch in CONFUSIONS and r < P_SUBSTITUTE:
            out.append(CONFUSIONS[ch])
        elif r > 1 - P_DROP:
            continue
        else:
            out.append(ch)
    return "".join(out)


def plan_scenarios(pool: Sequence[dict], n: int, language: str, queue_of=queue_for,
                   seed: int = SEED) -> dict[str, list[int]]:
    """Test rows for each scenario, disjoint. `pool` items are `{row, label, language}`.

    Raises ValueError when the pool cannot fill a scenario, rather than quietly repeating documents.
    """
    rng = random.Random(seed)
    free = sorted(pool, key=lambda d: d["row"])
    rng.shuffle(free)
    plan: dict[str, list[int]] = {}

    def take(pred, k: int, name: str, exact: bool = True) -> list[dict]:
        got = [d for d in free if pred(d)][:k]
        if exact and len(got) < k:
            raise ValueError(f"{name}: need {k} documents, the pool has {len(got)} left")
        taken = {d["row"] for d in got}
        free[:] = [d for d in free if d["row"] not in taken]
        return got

    plan["language_shift"] = [d["row"] for d in take(lambda d: d["language"] == language, n, "language_shift", exact=False)]
    if not plan["language_shift"]:
        raise ValueError(f"no documents in language {language!r}")
    plan["baseline"] = [d["row"] for d in take(lambda d: True, n, "baseline")]
    plan["noisy"] = [d["row"] for d in take(lambda d: True, n, "noisy")]

    per_class = n // 10  # five classes, half of the traffic
    by_queue: dict[str, Counter] = defaultdict(Counter)
    for d in free:
        by_queue[queue_of(d["label"])][d["label"]] += 1
    biggest = sorted(by_queue, key=lambda q: -sum(by_queue[q].values()))[:5]
    shift_classes = [by_queue[q].most_common(1)[0][0] for q in biggest]
    shifted = []
    for label in shift_classes:
        shifted += take(lambda d, label=label: d["label"] == label, per_class, f"class_shift {label}")
    rest = take(lambda d: d["label"] not in shift_classes, n - len(shifted), "class_shift rest")
    plan["class_shift"] = [d["row"] for d in shifted + rest]
    return plan


def shift_classes(plan_rows: Sequence[int], labels: dict[int, str]) -> list[str]:
    """The classes that dominate a window: those with at least a tenth of it."""
    counts = Counter(labels[r] for r in plan_rows)
    return sorted(k for k, v in counts.items() if v >= len(plan_rows) // 10)


def load_pool() -> tuple[object, list[dict]]:
    from datasets import load_dataset
    test = load_dataset("gretelai/synthetic_pii_finance_multilingual", split="test")
    rows, _ = candidate_rows(test)
    golden = {json.loads(line)["id"] for line in GOLDEN.read_text().splitlines()}
    types, langs = test["document_type"], test["language"]
    return test, [dict(row=r, label=types[r], language=langs[r]) for r in rows if r not in golden]


def build_docs(test, rows: Sequence[int], scenario: str) -> list[dict]:
    rng = random.Random(f"{SEED}-{scenario}")
    texts = [test[r]["generated_text"] for r in rows]
    if scenario == "noisy":
        texts = [corrupt(t, rng) for t in texts]
    return [dict(id=f"{scenario}-{r}", text=t) for r, t in zip(rows, texts, strict=True)]


def describe(plan: dict[str, list[int]], pool: Sequence[dict]) -> dict:
    by_row = {d["row"]: d for d in pool}
    out = {}
    for name, rows in plan.items():
        langs = Counter(by_row[r]["language"] for r in rows)
        queues = Counter(queue_for(by_row[r]["label"]) for r in rows)
        out[name] = dict(n=len(rows), classes=len({by_row[r]["label"] for r in rows}),
                         top_languages=langs.most_common(3), top_queues=queues.most_common(3),
                         dominant_classes=shift_classes(rows, {r: by_row[r]["label"] for r in rows})
                         if name == "class_shift" else None)
    return out


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=500, help="documents per scenario")
    ap.add_argument("--language", default="German", help="the language of the language_shift scenario")
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = ap.parse_args()
    test, pool = load_pool()
    plan = plan_scenarios(pool, args.n, args.language)
    if args.dry_run:
        print(json.dumps(describe(plan, pool), indent=1))
        return
    headers = auth_headers(os.getenv("MODAL_PROXY_TOKEN") if "modal" in args.url else None)
    for name in args.scenarios:
        recs = asyncio.run(send_all(args.url, build_docs(test, plan[name], name), args.concurrency, headers,
                                    warmup=False))
        print(name, json.dumps(summarize(recs)), flush=True)


if __name__ == "__main__":
    main()
