"""Compare the accuracy in the newest Inspect log of each LLM with eval/report.py's cached predictions.

    uv run --group inspect eval/inspect_compare.py

Fails if the two differ by more than 1 point. Also prints how many documents got the same label.
"""

import argparse
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

from eval.predict import read_jsonl

MODELS = {"qwen": "qwen", "openai": "gpt-4.1-mini"}  # our name -> text in Inspect's model name


def newest_log(logs: Path, needle: str):
    infos = list(list_eval_logs(str(logs)))
    for info in sorted(infos, key=lambda i: i.mtime or 0, reverse=True):
        log = read_eval_log(info, resolve_attachments=False)
        if log.status == "success" and needle in log.eval.model and log.samples:
            return log
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--predictions", type=Path, default=Path("predictions"))
    ap.add_argument("--max-diff", type=float, default=0.01)
    args = ap.parse_args()

    bad = False
    print("| Model | Inspect accuracy | report.py accuracy | Difference | Same label |")
    print("| --- | --- | --- | --- | --- |")
    for name, needle in MODELS.items():
        log = newest_log(args.logs, needle)
        if log is None:
            print(f"| {name} | no successful log in {args.logs} | | | |")
            bad = True
            continue
        cached = {r["id"]: r for r in read_jsonl(args.predictions / f"{name}_golden_v1.jsonl")}
        inspect_ok = {s.id: s.scores["exact_label"].value == "C" for s in log.samples}
        inspect_label = {s.id: s.scores["exact_label"].answer for s in log.samples}
        ids = sorted(inspect_ok)
        acc_i = sum(inspect_ok[i] for i in ids) / len(ids)
        acc_r = sum(cached[i]["correct"] for i in ids) / len(ids)
        same = sum(inspect_label[i] == cached[i]["pred"] for i in ids) / len(ids)
        bad |= abs(acc_i - acc_r) > args.max_diff
        print(f"| {name} | {acc_i:.1%} | {acc_r:.1%} | {abs(acc_i - acc_r) * 100:.1f} points | {same:.1%} |")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
