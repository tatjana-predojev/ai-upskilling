"""Regression gate: fail if a model's golden-set macro-F1 falls too far below its recorded baseline.

    uv run eval/check.py            # what CI runs on every pull request
    uv run eval/check.py --update   # record the current scores as the new baseline

The classical models are loaded from models/ and scored live on the golden set, so a change to the
prediction code (text handling, label mapping) shows up. qwen, encoder and openai are not called: their
committed predictions/<model>_golden_v1.jsonl are re-scored, so a change to the metrics shows up.
The baseline and the allowed drop are in results/thresholds.json.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from eval import metrics
from eval.predict import read_jsonl
from eval.predictors import ClassicalPredictor

THRESHOLDS = Path("results/thresholds.json")
GOLDEN = Path("data/golden_v1.jsonl")
CLASSICAL = ("lgbm", "logreg")
CACHED = ("qwen", "qwen-sft", "qwen-grpo", "encoder", "openai")


def golden_hash_problem(golden: Path, readme: Path) -> str | None:
    """None if the golden file matches the SHA-256 recorded in data/README.md."""
    recorded = re.search(r"\b[0-9a-f]{64}\b", readme.read_text(encoding="utf-8"))
    actual = hashlib.sha256(golden.read_bytes()).hexdigest()
    if recorded is None or recorded.group() != actual:
        return f"{golden} has SHA-256 {actual}, but {readme} records {recorded and recorded.group()}"
    return None


def cached_macro_f1(path: Path, golden: list[dict], labels: list[str]) -> float:
    """Macro-F1 of a cached prediction file. It must cover every golden document with the same gold label."""
    by_id = {r["id"]: r for r in read_jsonl(path)}
    missing = [d["id"] for d in golden if d["id"] not in by_id]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} golden documents have no prediction")
    wrong = [d["id"] for d in golden if by_id[d["id"]]["gold"] != d["document_type"]]
    if wrong:
        raise SystemExit(f"{path}: gold labels differ from the golden set for ids {wrong[:5]}")
    recs = [by_id[d["id"]] for d in golden]
    return metrics.macro_f1([r["gold"] for r in recs], [r["pred"] for r in recs], labels)


def classical_macro_f1(name: str, golden: list[dict], labels: list[str]) -> float:
    preds = ClassicalPredictor(name).predict([d["text"] for d in golden])
    return metrics.macro_f1([d["document_type"] for d in golden], [p.label for p in preds], labels)


def regressions(scores: dict[str, float], baseline: dict[str, float], tolerance: float) -> list[str]:
    """One message per model scoring more than `tolerance` below its baseline, or missing a baseline."""
    out = []
    for name, score in scores.items():
        if name not in baseline:
            out.append(f"{name}: no baseline in {THRESHOLDS}; run with --update")
        elif score < baseline[name] - tolerance:
            out.append(f"{name}: macro-F1 {score:.3f} is below baseline {baseline[name]:.3f} "
                       f"by more than {tolerance:g}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="write the current scores as the baseline")
    ap.add_argument("--predictions", type=Path, default=Path("predictions"))
    args = ap.parse_args()

    problem = golden_hash_problem(GOLDEN, Path("data/README.md"))
    if problem:
        raise SystemExit(problem)
    golden = read_jsonl(GOLDEN)
    labels = sorted({d["document_type"] for d in golden})
    scores = {name: classical_macro_f1(name, golden, labels) for name in CLASSICAL}
    scores |= {name: cached_macro_f1(args.predictions / f"{name}_{GOLDEN.stem}.jsonl", golden, labels)
               for name in CACHED}

    if args.update:
        old = json.loads(THRESHOLDS.read_text()) if THRESHOLDS.exists() else {}
        THRESHOLDS.write_text(json.dumps(
            {"tolerance": old.get("tolerance", 0.05),
             "macro_f1": {k: round(v, 4) for k, v in scores.items()}}, indent=2) + "\n")
        print(f"wrote {THRESHOLDS}")
        return

    config = json.loads(THRESHOLDS.read_text())
    baseline, tolerance = config["macro_f1"], config["tolerance"]
    failed = regressions(scores, baseline, tolerance)
    lines = ["| Model | Macro-F1 | Baseline | Floor | Status |", "| --- | --- | --- | --- | --- |"]
    for name, score in scores.items():
        floor = baseline.get(name, float("nan")) - tolerance
        lines.append(f"| {name} | {score:.3f} | {baseline.get(name, float('nan')):.3f} | {floor:.3f} | "
                     f"{'FAIL' if any(m.startswith(name + ':') for m in failed) else 'ok'} |")
    report = "\n".join(lines)
    print(report)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):  # shown on the workflow run's page
        Path(summary).write_text(f"## Golden-set macro-F1 (allowed drop {tolerance:g})\n\n{report}\n")
    if failed:
        raise SystemExit("\n".join(["", "Regression:", *failed]))


if __name__ == "__main__":
    main()
