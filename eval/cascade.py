"""Simulate the cascade policy on cached predictions and choose its thresholds.

    uv run eval/cascade.py

Thresholds are chosen on the 1,000-document LLM sample and then checked, unchanged, on the golden set.
Selection rule: the cheapest point with at least 99% accuracy on auto-routed documents and at most 5%
abstention (ties: lower abstention, then higher accuracy). Writes results/cascade.md and
results/figures/cascade.png. No model calls.
"""
import argparse
import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from router.policy import ABSTAIN, ESCALATE, ROUTE, Pred, decide  # noqa: E402
from serving.cost_analysis import cost_usd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "predictions"
RESULTS = ROOT / "results"
ESCALATION_MODELS = ("qwen-sft", "openai")
T_ENCODER = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.01)  # 1.01: always escalate
T_LLM = (0.0, 0.5, 0.8, 0.9, 0.99, 0.999)  # 0.0: never abstain on LLM doubt
MIN_ACCURACY, MAX_ABSTAIN = 0.99, 0.05


@dataclass(frozen=True)
class Outcome:
    route: str  # ROUTE, ROUTE_LLM or ABSTAIN
    label: str | None
    gold: str
    escalated: bool
    latency_s: float


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_aligned(model: str, suffix: str) -> list[dict]:
    return sorted(read_jsonl(PRED / f"{model}_{suffix}.jsonl"), key=lambda r: r["id"])


def check_aligned(*sets: list[dict]) -> None:
    ids = [[r["id"] for r in s] for s in sets]
    if any(i != ids[0] for i in ids):
        raise SystemExit("prediction files do not cover the same document ids")
    if any(r["error"] for s in sets for r in s):
        raise SystemExit("prediction files contain errors")


def simulate(enc: list[dict], llm: list[dict], t_encoder: float, t_llm: float,
             trust_agreement: bool = True) -> list[Outcome]:
    out = []
    for e, m in zip(enc, llm, strict=True):
        ep = Pred(e["pred"], e["confidence_calibrated"])
        first = decide(ep, None, t_encoder, t_llm, trust_agreement)
        if first.route == ROUTE:
            out.append(Outcome(ROUTE, first.label, e["gold"], False, e["latency_s"]))
            continue
        assert first.route == ESCALATE
        d = decide(ep, Pred(m["pred"], m["confidence"]), t_encoder, t_llm, trust_agreement)
        out.append(Outcome(d.route, d.label, e["gold"], True, e["latency_s"] + m["latency_s"]))
    return out


def point_metrics(outcomes: list[Outcome], enc_cost: float, llm_cost: float) -> dict:
    """Metrics for one operating point. Costs are USD per document."""
    n = len(outcomes)
    auto = [o for o in outcomes if o.route != ABSTAIN]
    escalated = sum(o.escalated for o in outcomes)
    return dict(
        auto_accuracy=sum(o.label == o.gold for o in auto) / len(auto) if auto else float("nan"),
        auto_share=len(auto) / n,
        escalation=escalated / n,
        abstention=sum(o.route == ABSTAIN for o in outcomes) / n,
        usd_per_1k=(enc_cost + llm_cost * escalated / n) * 1000,
        p95_latency_s=float(np.percentile([o.latency_s for o in outcomes], 95)),
    )


def meets_rule(m: dict) -> bool:
    return m["auto_accuracy"] >= MIN_ACCURACY and m["abstention"] <= MAX_ABSTAIN


def choose(points: list[dict]) -> tuple[dict, bool]:
    """The cheapest point that meets the rule; if none does, the closest one, and False."""
    ok = [p for p in points if meets_rule(p)]
    if ok:
        return min(ok, key=lambda p: (p["usd_per_1k"], p["abstention"], -p["auto_accuracy"])), True
    # Closest: smallest shortfall in accuracy plus excess abstention, then cheapest.
    return min(points, key=lambda p: (max(0.0, MIN_ACCURACY - p["auto_accuracy"])
                                      + max(0.0, p["abstention"] - MAX_ABSTAIN), p["usd_per_1k"])), False


def error_overlap(enc: list[dict], llm: list[dict]) -> dict:
    """How the encoder's and the LLM's errors relate (each model's own prediction, no thresholds)."""
    pairs = list(zip(enc, llm, strict=True))
    return dict(n=len(enc), enc_errors=sum(not e["correct"] for e in enc),
                llm_errors=sum(not m["correct"] for m in llm),
                both_wrong=sum(not e["correct"] and not m["correct"] for e, m in pairs),
                same_wrong_label=sum(not e["correct"] and not m["correct"] and e["pred"] == m["pred"]
                                     for e, m in pairs),
                llm_fixes=sum(not e["correct"] and m["correct"] for e, m in pairs),
                llm_breaks=sum(e["correct"] and not m["correct"] for e, m in pairs))


def per_doc_cost(model: str, recs: list[dict]) -> float:
    return cost_usd(recs, model) / len(recs)


def grid(enc: list[dict], llm: list[dict], enc_cost: float, llm_cost: float, trust: bool) -> list[dict]:
    pts = []
    for te, tl in product(T_ENCODER, T_LLM):
        m = point_metrics(simulate(enc, llm, te, tl, trust), enc_cost, llm_cost)
        pts.append(dict(t_encoder=te, t_llm=tl, trust_agreement=trust, **m))
    return pts


def alone(recs: list[dict], model: str) -> dict:
    return dict(accuracy=sum(r["correct"] for r in recs) / len(recs),
                usd_per_1k=per_doc_cost(model, recs) * 1000,
                p95_latency_s=float(np.percentile([r["latency_s"] for r in recs], 95)))


def fmt_t(t: float) -> str:
    return "always" if t > 1 else f"{t:g}"


def fmt_row(p: dict) -> str:
    return (f"| {fmt_t(p['t_encoder'])} | {p['t_llm']:g} | {p['auto_accuracy']:.1%} | {p['escalation']:.1%} | "
            f"{p['abstention']:.1%} | {p['usd_per_1k']:.4f} | {p['p95_latency_s']:.2f} |")


GRID_HEAD = ("| t_encoder | t_llm | Auto-routed accuracy | Escalation | Abstention | USD per 1k | p95 latency (s) |\n"
             "| --- | --- | --- | --- | --- | --- | --- |")


def plot(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"qwen-sft": "#1b6ca8", "openai": "#d9822b"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model, r in results.items():
        pts = [p for p in r["grid"] if p["abstention"] <= 0.3 and p["auto_share"] > 0]
        ax.scatter([100 * p["abstention"] for p in pts], [100 * p["auto_accuracy"] for p in pts],
                   s=14, alpha=0.35, color=colors[model], label=f"{model} (grid points)")
        c = r["chosen"]
        ax.scatter([100 * c["abstention"]], [100 * c["auto_accuracy"]], s=90, marker="*", color=colors[model],
                   edgecolor="black", zorder=5, label=f"{model} chosen")
    ax.axhline(100 * MIN_ACCURACY, color="grey", ls="--", lw=1)
    ax.axvline(100 * MAX_ABSTAIN, color="grey", ls="--", lw=1)
    ax.set_xlabel("Abstention rate (%)")
    ax.set_ylabel("Accuracy on auto-routed documents (%)")
    ax.set_title("Cascade operating points, 1,000-document sample")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    enc_s, enc_g = load_aligned("encoder", "llm1000"), load_aligned("encoder", "golden_v1")
    enc_cost = per_doc_cost("encoder", enc_s)
    results: dict[str, dict] = {}
    for model in ESCALATION_MODELS:
        llm_s, llm_g = load_aligned(model, "llm1000"), load_aligned(model, "golden_v1")
        check_aligned(enc_s, llm_s)
        check_aligned(enc_g, llm_g)
        llm_cost = per_doc_cost(model, llm_s)
        pts = grid(enc_s, llm_s, enc_cost, llm_cost, True) + grid(enc_s, llm_s, enc_cost, llm_cost, False)
        chosen, ok = choose(pts)

        def on_golden(p: dict) -> dict:
            return point_metrics(simulate(enc_g, llm_g, p["t_encoder"], p["t_llm"], p["trust_agreement"]),
                                 enc_cost, llm_cost)

        # Stricter alternative: also has to meet the rule on the golden set (so no longer an independent check).
        both = [p for p in pts if meets_rule(p) and meets_rule(on_golden(p))]
        strict = choose(both)[0] if both else None
        by_rule = {t: choose([p for p in pts if p["trust_agreement"] == t]) for t in (True, False)}
        results[model] = dict(grid=pts, chosen=chosen, meets_rule=ok, golden=on_golden(chosen),
                              strict=(strict, on_golden(strict)) if strict else None,
                              llm_cost=llm_cost,
                              by_rule={t: (p, ok2, on_golden(p)) for t, (p, ok2) in by_rule.items()},
                              overlap_sample=error_overlap(enc_s, llm_s),
                              overlap_golden=error_overlap(enc_g, llm_g),
                              alone_sample=alone(llm_s, model), alone_golden=alone(llm_g, model))
    results["_encoder"] = dict(alone_sample=alone(enc_s, "encoder"), alone_golden=alone(enc_g, "encoder"))
    plot({m: results[m] for m in ESCALATION_MODELS}, RESULTS / "figures" / "cascade.png")
    (RESULTS / "cascade.md").write_text(render(results))
    print((RESULTS / "cascade.md").read_text())


def render(res: dict) -> str:
    enc = res["_encoder"]
    best = min(ESCALATION_MODELS, key=lambda m: (not res[m]["meets_rule"], res[m]["chosen"]["usd_per_1k"]))
    c, g = res[best]["chosen"], res[best]["golden"]
    lines = ["# Cascade policy (Phase 4, step 1)", "",
             "Simulated offline on cached predictions: no model calls. Thresholds are chosen on the "
             "1,000-document LLM sample and then scored unchanged on the golden set (300 documents).", "",
             "Policy: the encoder's temperature-scaled confidence at or above `t_encoder` routes the document. "
             "Otherwise the escalation LLM is asked; its label is accepted if its confidence is at least "
             "`t_llm` or (with `trust_agreement`) if it equals the encoder's label. Otherwise the document "
             "is abstained to human review. Selection rule: cheapest point with at least "
             f"{MIN_ACCURACY:.0%} accuracy on auto-routed documents and at most {MAX_ABSTAIN:.0%} abstention.", "",
             "## Chosen operating point", ""]
    head = (f"escalation model `{best}`, `t_encoder` = {fmt_t(c['t_encoder'])}, `t_llm` = {c['t_llm']:g}, "
            f"trust_agreement = {c['trust_agreement']}")
    lines.append(f"**{head[0].upper() + head[1:]}.**" if res[best]["meets_rule"]
                 else f"**No point meets the rule. Closest: {head}.**")
    lines += ["", "| Set | Auto-routed accuracy | Auto-routed share | Escalation | Abstention | USD per 1k | p95 latency (s) |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, m in (("Sample (1,000, chosen on)", c), ("Golden (300, check)", g)):
        lines.append(f"| {name} | {m['auto_accuracy']:.1%} | {m['auto_share']:.1%} | {m['escalation']:.1%} | "
                     f"{m['abstention']:.1%} | {m['usd_per_1k']:.4f} | {m['p95_latency_s']:.2f} |")
    if not meets_rule(g):
        lines += ["", f"**The golden-set check fails the rule:** auto-routed accuracy is {g['auto_accuracy']:.1%} "
                  f"(need {MIN_ACCURACY:.0%}). The sample's 99% rests on a handful of errors in about 1,000 "
                  "documents, and the golden set has equal class weights, so it is harder (the encoder alone "
                  f"scores {enc['alone_golden']['accuracy']:.1%} there against {enc['alone_sample']['accuracy']:.1%} on the sample). "
                  "Treat the thresholds as a starting point and re-tune them on the deployed service in step 2."]
    lines += ["", "## Both escalation models at their best point (sample / golden)", "",
              "| Escalation model | Meets rule | t_encoder | t_llm | trust_agreement | Auto acc. | Escalation | Abstention | USD per 1k (sample) | p95 s (sample) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in ESCALATION_MODELS:
        for flag, (p, ok, gm) in res[m]["by_rule"].items():
            lines.append(f"| {m} | {'yes' if ok else 'no'} | {fmt_t(p['t_encoder'])} | {p['t_llm']:g} | {flag} | "
                         f"{p['auto_accuracy']:.1%} / {gm['auto_accuracy']:.1%} | {p['escalation']:.1%} / {gm['escalation']:.1%} | "
                         f"{p['abstention']:.1%} / {gm['abstention']:.1%} | {p['usd_per_1k']:.4f} | {p['p95_latency_s']:.2f} |")
    lines += ["", "## A stricter alternative", "",
              "The cheapest point that meets the rule on the sample **and** on the golden set. It uses the golden "
              "set to choose, so its golden numbers are no longer an independent check.", "",
              "| Escalation model | t_encoder | t_llm | trust_agreement | Auto acc. (sample / golden) | Escalation | Abstention | USD per 1k | p95 s |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in ESCALATION_MODELS:
        if res[m]["strict"] is None:
            lines.append(f"| {m} | no point meets the rule on both sets | | | | | | | |")
            continue
        p, gm = res[m]["strict"]
        lines.append(f"| {m} | {fmt_t(p['t_encoder'])} | {p['t_llm']:g} | {p['trust_agreement']} | "
                     f"{p['auto_accuracy']:.1%} / {gm['auto_accuracy']:.1%} | {p['escalation']:.1%} / {gm['escalation']:.1%} | "
                     f"{p['abstention']:.1%} / {gm['abstention']:.1%} | {p['usd_per_1k']:.4f} | {p['p95_latency_s']:.2f} |")
    lines += ["", "## Compared with each model alone (every document, no abstention)", "",
              "| Model | Sample accuracy | Golden accuracy | USD per 1k (sample) | p95 latency (s, sample) |",
              "| --- | --- | --- | --- | --- |"]
    for name, s, gd in (("encoder", enc["alone_sample"], enc["alone_golden"]),
                        *((m, res[m]["alone_sample"], res[m]["alone_golden"]) for m in ESCALATION_MODELS)):
        lines.append(f"| {name} | {s['accuracy']:.1%} | {gd['accuracy']:.1%} | {s['usd_per_1k']:.4f} | {s['p95_latency_s']:.2f} |")
    lines += ["", "## Do the encoder's and the LLM's errors overlap?", "",
              "Each model's own prediction on every document, no thresholds.", "",
              "| Escalation model | Set | Encoder errors | LLM errors | Both wrong | Both wrong, same label | LLM right, encoder wrong | LLM wrong, encoder right |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in ESCALATION_MODELS:
        for name, o in (("sample", res[m]["overlap_sample"]), ("golden", res[m]["overlap_golden"])):
            lines.append(f"| {m} | {name} | {o['enc_errors']} | {o['llm_errors']} | {o['both_wrong']} | "
                         f"{o['same_wrong_label']} | {o['llm_fixes']} | {o['llm_breaks']} |")
    lines += ["", "![accuracy against abstention](figures/cascade.png)", "", "## Notes", "",
              "- Cost is per document from the cached runs: the encoder at its batched L4 seconds "
              "(the CPU price in the router is measured in step 2), `openai` at tokens times list price, "
              "`qwen-sft` at the wall time of its sample run times the Modal L4 price (full load; an idle server "
              "costs more per document, `openai` has no idle cost). The LLM cost is applied to escalated "
              "documents only and the same per-document costs are used on the golden set.",
              "- Latency: per document, the encoder's latency plus the LLM's for escalated documents, from the "
              "cached runs. The encoder's was measured one document at a time from the laptop and the LLMs' "
              "with 32 requests in flight, so these are rough estimates; step 2 measures the deployed service.",
              "- Thresholds are tuned on the sample, so its numbers are optimistic; the golden row is the check.",
              "", "## Full grid (trust_agreement = true, sample)", ""]
    for m in ESCALATION_MODELS:
        lines += [f"<details><summary>{m}</summary>", "", GRID_HEAD]
        lines += [fmt_row(p) for p in res[m]["grid"] if p["trust_agreement"]]
        lines += ["", "</details>", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
