"""Cost per 1,000 documents: self-hosted Qwen on Modal vs. the OpenAI API.

Reads the prediction files written by client_classifier.py and prints a Markdown table.

    uv run serving/cost_analysis.py predictions/qwen_*.jsonl predictions/openai_*.jsonl

OpenAI cost comes from the recorded tokens times the list price.
Qwen cost comes from the run's wall time times the Modal container price (GPU + CPU + memory).
That is the cost at full load: the container was busy for the whole run. The break-even column
says how busy a container must be on average before self-hosting stops being cheaper than OpenAI.
Encoder cost comes from `gpu_s`, the L4 seconds its batched pass used (model loading and idle time are
excluded), times the same container price. The one-off training cost is read from
results/encoder_training.json.
"""
import argparse
import json
from pathlib import Path

# Prices checked 2026-12-14. Update them here when they change.
# OpenAI, standard tier, USD per 1M tokens: https://developers.openai.com/api/docs/pricing
OPENAI_PRICES = {
    "openai": {"input": 0.40, "cached_input": 0.10, "output": 1.60},  # gpt-4.1-mini
}
# Modal, USD per second: https://modal.com/pricing
MODAL_L4_PER_S = 0.000206
MODAL_CPU_CORE_PER_S = 0.0000131  # per physical core (= 2 vCPU)
MODAL_MEM_GIB_PER_S = 0.00000222


# Physical cores billed for the encoder container; keep equal to CPU_CORES in training/modal_env.py.
ENCODER_CPU_CORES = 4.0
# The router container (router/serve_modal.py, CPU only); keep equal to CPU_CORES and MEMORY_MIB there.
ROUTER_CPU_CORES = 4.0
ROUTER_MEM_GIB = 8.0
ENCODER_TRAINING = Path("results/encoder_training.json")


def router_per_s() -> float:
    """USD per second the router container is busy (CPU and memory, no GPU)."""
    return ROUTER_CPU_CORES * MODAL_CPU_CORE_PER_S + ROUTER_MEM_GIB * MODAL_MEM_GIB_PER_S


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def wall_seconds(recs: list[dict]) -> float:
    """Time spent running: first request to last answer, summed over runs (run_id, if recorded)."""
    runs: dict[str | None, list[dict]] = {}
    for r in recs:
        runs.setdefault(r.get("run_id"), []).append(r)
    return sum(max(r["started_at"] + r["latency_s"] for r in run) - min(r["started_at"] for r in run)
               for run in runs.values())


def modal_per_s(cpu_cores: float, mem_gib: float) -> float:
    return MODAL_L4_PER_S + cpu_cores * MODAL_CPU_CORE_PER_S + mem_gib * MODAL_MEM_GIB_PER_S


def busy_seconds(recs: list[dict], model: str) -> float:
    """Seconds the container was working: the batched L4 time for the encoder, else the wall time."""
    if model == "encoder":
        return sum(r["gpu_s"] for r in recs if r.get("gpu_s") is not None)
    return wall_seconds(recs)


def cost_usd(recs: list[dict], model: str, cpu_cores: float | None = None, mem_gib: float = 0.0) -> float:
    """Total cost of the recorded calls: tokens x list price (API) or busy time x container price."""
    if cpu_cores is None:
        cpu_cores = ENCODER_CPU_CORES if model == "encoder" else 1.0
    if model in OPENAI_PRICES:
        p = OPENAI_PRICES[model]
        # Cached tokens are not recorded, so this is the list-price upper bound.
        return sum((r["prompt_tokens"] or 0) * p["input"] + (r["completion_tokens"] or 0) * p["output"]
                   for r in recs if r["error"] is None) / 1e6
    return modal_per_s(cpu_cores, mem_gib) * busy_seconds(recs, model)


def analyse(path: Path, cpu_cores: float, mem_gib: float) -> dict:
    recs = load(path)
    model = recs[0]["model"]
    if model == "encoder":
        cpu_cores = ENCODER_CPU_CORES
    ok = [r for r in recs if r["error"] is None]
    n = len(recs)
    prompt = sum(r["prompt_tokens"] or 0 for r in ok)
    completion = sum(r["completion_tokens"] or 0 for r in ok)
    seconds = busy_seconds(recs, model)
    row = dict(file=path.name, model=model, n=n, errors=n - len(ok),
               accuracy=sum(r["correct"] for r in recs) / n,
               prompt_per_doc=prompt / max(len(ok), 1), completion_per_doc=completion / max(len(ok), 1),
               seconds=seconds, docs_per_s=n / seconds)
    row["cost_per_1k"] = cost_usd(recs, model, cpu_cores, mem_gib) / n * 1000
    if model in OPENAI_PRICES:
        row["basis"] = "tokens x list price"
    else:
        row["per_hour"] = modal_per_s(cpu_cores, mem_gib) * 3600
        row["basis"] = (f"L4 + {cpu_cores:g} cores, batched L4 seconds" if model == "encoder"
                        else f"L4 + {cpu_cores:g} cores + {mem_gib:g} GiB at full load")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="prediction .jsonl files")
    ap.add_argument("--cpu-cores", type=float, default=1.0,
                    help="physical cores billed for the vLLM container; ~1 measured on 2026-12-14 "
                         "(Modal usage: CPU cost / L4 cost x 0.000206 / 0.0000131)")
    ap.add_argument("--mem-gib", type=float, default=0.0,
                    help="memory billed for the vLLM container in GiB; Modal's usage page showed no "
                         "separate memory line on 2026-12-14, so it is left out by default")
    args = ap.parse_args()

    rows = [analyse(f, args.cpu_cores, args.mem_gib) for f in args.files]
    api = [r for r in rows if r["model"] in OPENAI_PRICES]
    ref = min(api, key=lambda r: r["cost_per_1k"]) if api else None

    print("| File | Model | n | Accuracy | Prompt tok/doc | Output tok/doc | Docs/s | "
          "USD per 1k docs | Basis | Break-even utilization vs API |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        breakeven = "-"
        if ref and r["model"] not in OPENAI_PRICES:
            # Self-hosting is cheaper while average utilization stays above this share.
            breakeven = f"{r['cost_per_1k'] / ref['cost_per_1k']:.1%}"
        print(f"| {r['file']} | {r['model']} | {r['n']} | {r['accuracy']:.1%} | "
              f"{r['prompt_per_doc']:.0f} | {r['completion_per_doc']:.1f} | {r['docs_per_s']:.2f} | "
              f"{r['cost_per_1k']:.4f} | {r['basis']} | {breakeven} |")
    if ENCODER_TRAINING.exists() and any(r["model"] == "encoder" for r in rows):
        t = json.loads(ENCODER_TRAINING.read_text())
        print(f"\nEncoder training (one-off): {t['function_seconds'] / 60:.1f} min on an L4, "
              f"US${t['usd']:.2f} ({t['epochs_run']} epochs, {t['train_docs']:,} docs).")
    for r in rows:
        if "per_hour" in r and r["model"] != "encoder":
            print(f"\n{r['file']}: container costs ${r['per_hour']:.2f}/hour while up; "
                  f"at full load it processes {r['docs_per_s'] * 3600:,.0f} docs/hour.")


if __name__ == "__main__":
    main()
