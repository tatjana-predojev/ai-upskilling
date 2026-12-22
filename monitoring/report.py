"""Drift report from the router's request log: PSI, confidence, escalation, abstention, latency, cost.

    uv run monitoring/report.py --log logs/requests.jsonl

Windows are found by request id (`<scenario>-<row>`, see `monitoring/replay.py`); the last record per id
wins. The reference class mix is the encoder's predictions on the LLM sample. The `baseline` window is
the reference for the confidence and abstention alerts. Rules are in `monitoring/alerts.json`. Writes
`results/monitoring.md` (the tables between the markers; the text around them is kept) and figures.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.cascade import load_aligned, simulate  # noqa: E402
from monitoring.metrics import CONF_EDGES, evaluate, window_metrics  # noqa: E402
from monitoring.replay import SCENARIOS  # noqa: E402
from router.policy import T_ENCODER, T_LLM, TRUST_AGREEMENT, queue_for  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "monitoring" / "alerts.json"
OUT = ROOT / "results" / "monitoring.md"
FIGURES = ROOT / "results" / "figures"
START, END = "<!-- tables:start -->", "<!-- tables:end -->"


def windows(records: list[dict]) -> dict[str, list[dict]]:
    """Group request-log records by the scenario in their id; the last record for an id wins."""
    last = {r["id"]: r for r in records}
    out: dict[str, list[dict]] = {s: [] for s in SCENARIOS}
    for rid, r in last.items():
        scenario, _, _ = str(rid).rpartition("-")
        if scenario in out:
            out[scenario].append(r)
    return {k: v for k, v in out.items() if v}


def offline_reference() -> tuple[dict[str, int], dict]:
    """Class counts, mean confidence and abstention rate of the LLM sample from cached predictions."""
    enc, llm = load_aligned("encoder", "llm1000"), load_aligned("qwen-sft", "llm1000")
    decisions = simulate(enc, llm, T_ENCODER, T_LLM, TRUST_AGREEMENT)
    stats = dict(n=len(enc), mean_confidence=sum(r["confidence_calibrated"] for r in enc) / len(enc),
                 abstain_rate=sum(d.route == "abstain" for d in decisions) / len(enc),
                 escalation_rate=sum(d.escalated for d in decisions) / len(enc))
    return dict(Counter(r["pred"] for r in enc)), stats


def tables(results: dict[str, dict], alerts: dict[str, list[str]], ref: dict, rules: dict) -> str:
    head = ("| window | n | errors | PSI queues | PSI classes | mean conf | escalated | abstained | p95 ms | USD / 1,000 | alerts |\n"
            "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|\n")
    rows = [f"| reference (LLM sample, offline) | {ref['n']} | 0 | 0 | 0 | {ref['mean_confidence']:.3f} | "
            f"{ref['escalation_rate']:.1%} | {ref['abstain_rate']:.1%} | | | |"]
    for name, m in results.items():
        rows.append(f"| {name} | {m['n']} | {m['errors']} | {m['psi_queue']:.3f} | {m['psi_class']:.3f} | "
                    f"{m['mean_confidence']:.3f} | {m['escalation_rate']:.1%} | {m['abstain_rate']:.1%} | "
                    f"{m['p95_ms']:.0f} | {m['usd_per_1k']:.4f} | {', '.join(alerts[name]) or 'none'} |")
    hist = "| window | " + " | ".join(f"{lo:g}-{min(hi, 1):g}" for lo, hi in zip(CONF_EDGES, CONF_EDGES[1:])) + " |\n"
    hist += "|---|" + "--:|" * (len(CONF_EDGES) - 1) + "\n"
    hist += "".join(f"| {name} | " + " | ".join(f"{s:.1%}" for s in m["confidence_hist"]) + " |\n" for name, m in results.items())
    return (f"Alert rules (`monitoring/alerts.json`): PSI over queues above {rules['psi_queue_max']}; PSI over classes above "
            f"{rules['psi_class_max']}; abstention above "
            f"{rules['abstain_ratio_max']:g} times the baseline's (baseline raised to at least "
            f"{rules['abstain_baseline_floor']:.0%}); mean encoder confidence more than {rules['confidence_drop_max']} "
            f"below the baseline's.\n\n{head}" + "\n".join(rows) + f"\n\nShare of documents by encoder confidence:\n\n{hist}")


def figures(results: dict[str, dict], rules: dict) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = list(results)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [results[n]["psi_queue"] for n in names], 0.4, label="queues (9)")
    ax.bar(x + 0.2, [results[n]["psi_class"] for n in names], 0.4, label="classes (60)")
    ax.axhline(rules["psi_queue_max"], color="C0", ls="--", lw=1, label=f"alert at {rules['psi_queue_max']} (queues)")
    ax.axhline(rules["psi_class_max"], color="C1", ls="--", lw=1, label=f"alert at {rules['psi_class_max']} (classes)")
    ax.set_xticks(x, names)
    ax.set_ylabel("PSI against the LLM-sample reference")
    ax.legend()
    fig.tight_layout()
    psi_path = FIGURES / "monitoring_psi.png"
    fig.savefig(psi_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = [f"{lo:g}-{min(hi, 1):g}" for lo, hi in zip(CONF_EDGES, CONF_EDGES[1:])]
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        ax.bar(np.arange(len(bins)) + i * w - 0.4 + w / 2, results[n]["confidence_hist"], w, label=n)
    ax.set_xticks(range(len(bins)), bins)
    ax.set_xlabel("encoder confidence (temperature-scaled)")
    ax.set_ylabel("share of documents")
    ax.legend()
    fig.tight_layout()
    conf_path = FIGURES / "monitoring_confidence.png"
    fig.savefig(conf_path, dpi=150)
    plt.close(fig)
    return [psi_path, conf_path]


def write_report(body: str, path: Path = OUT) -> None:
    """Put `body` between the markers, keeping any text around them (the written analysis)."""
    block = f"{START}\n{body}\n{END}"
    if path.exists() and START in (old := path.read_text()) and END in old:
        head, rest = old.split(START, 1)
        path.write_text(head + block + rest.split(END, 1)[1])
    else:
        path.write_text(f"# Monitoring and drift (Phase 4, step 4)\n\n{block}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=ROOT / "logs" / "requests.jsonl")
    args = ap.parse_args()
    rules = json.loads(RULES.read_text())
    wins = windows([json.loads(line) for line in args.log.read_text().splitlines()])
    if "baseline" not in wins:
        raise SystemExit("no baseline records in the log: run monitoring/replay.py first")
    ref_counts, ref = offline_reference()
    results = {name: window_metrics(recs, ref_counts, queue_for) for name, recs in wins.items()}
    alerts = {name: evaluate(m, results["baseline"], rules) for name, m in results.items()}
    write_report(tables(results, alerts, ref, rules))
    figures(results, rules)
    print(json.dumps({n: dict(alerts=alerts[n], psi_queue=round(m["psi_queue"], 3), psi_class=round(m["psi_class"], 3),
                              mean_confidence=round(m["mean_confidence"], 3), abstain_rate=round(m["abstain_rate"], 3))
                      for n, m in results.items()}, indent=1))


if __name__ == "__main__":
    main()
