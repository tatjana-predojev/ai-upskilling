"""SFT data and chat format for the Qwen fine-tuning (Phase 3, step 1). Runs on a laptop, no GPU.

    uv run --group llm training/llm_data.py --k 100 --stats

The pure functions are tested in tests/test_llm_data.py. The CLI downloads the dataset and the Qwen
tokenizer from Hugging Face, prints class counts and token lengths of the examples, and checks that
the chat format is what vLLM renders.
"""

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from serving.client_classifier import messages
from training.common import SEED, label_list, leaking_positions, split_train_val

DATASET = "gretelai/synthetic_pii_finance_multilingual"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
GOLDEN_PATH = Path("data/golden_v1.jsonl")
GOLDEN_PREDICTIONS = Path("predictions/qwen_golden_v1.jsonl")


def answer(label: str) -> str:
    """The assistant answer the model is trained to give.

    The base model under the strict JSON schema writes `{ "label": "X" }` (spaces inside the braces)
    for about half of the documents and `{  \\n  "label": "X"  \\n}` for the rest. We checked raw
    answers from the served `qwen` and the token counts of all 300 golden predictions. The grammar
    allows any whitespace, so this is not a preference of the model. We train on the shorter form.
    `ensure_ascii=False` because the model writes non-ASCII characters as they are.
    """
    return '{ "label": ' + json.dumps(label, ensure_ascii=False) + " }"


def sft_example(doc: str, label: str, labels: list[str]) -> dict:
    """One chat example: exactly the prompt the harness sends, then the answer."""
    return {"messages": messages(doc, labels) + [{"role": "assistant", "content": answer(label)}]}


def per_class_sample(labels: list[str], k: int, seed: int = SEED) -> list[int]:
    """Sorted positions of at most `k` documents per class: stratified and deterministic.

    Each class is shuffled with its own generator, so adding or removing a class doesn't change the
    documents picked for the others.
    """
    by_class: dict[str, list[int]] = defaultdict(list)
    for pos, label in enumerate(labels):
        by_class[label].append(pos)
    picked: list[int] = []
    for label in sorted(by_class):
        positions = by_class[label]
        random.Random(f"{seed}:{label}").shuffle(positions)
        picked.extend(positions[:k])
    return sorted(picked)


MAX_SEQ_LENGTH = 800  # step 1 measured p95 = 750 and max = 788 tokens for k=100
IGNORE = -100  # label of tokens that carry no loss


def tokenize_example(tokenizer, example: dict, max_len: int = MAX_SEQ_LENGTH) -> dict:
    """input_ids, attention_mask and labels of one chat example, with the loss on the answer only.

    The prompt is rendered the way vLLM renders it (generation prompt included) and gets label -100.
    The completion is the answer, `<|im_end|>` and the `\\n` the chat template adds after it. Prompt and
    completion are tokenized separately and joined, so the split is exact. Never truncates: a longer
    example raises, because a cut answer would teach the model to stop early.
    """
    *prompt_msgs, reply = example["messages"]
    prompt = tokenizer.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False)
    completion = reply["content"] + "<|im_end|>\n"
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    ids = prompt_ids + completion_ids
    if len(ids) > max_len:
        raise ValueError(f"example has {len(ids)} tokens, more than max_len={max_len}")
    return dict(input_ids=ids, attention_mask=[1] * len(ids),
                labels=[IGNORE] * len(prompt_ids) + completion_ids)


def parse_answer(text: str, labels: list[str]) -> str | None:
    """The label in a model answer, or None for invalid JSON, a missing key or a label outside the list."""
    try:
        label = json.loads(text)["label"]
    except (ValueError, KeyError, TypeError):
        return None
    return label if isinstance(label, str) and label in set(labels) else None


def validation_metrics(gold: list[str], answers: list[str], labels: list[str]) -> dict:
    """Accuracy, macro-F1 and the share of invalid answers; an invalid answer counts as wrong."""
    from eval.metrics import macro_f1

    preds = [parse_answer(a, labels) for a in answers]
    shown = [p if p is not None else "<invalid>" for p in preds]
    return dict(n=len(gold), accuracy=sum(g == p for g, p in zip(gold, preds)) / len(gold),
                macro_f1=macro_f1(gold, shown, labels),
                invalid_share=sum(p is None for p in preds) / len(gold))


def split_positions(texts: list[str], types: list[str], golden_texts: list[str],
                    llm_texts: list[str]) -> dict:
    """The encoder's train / validation split, with the LLM-sample near-duplicates left out of train.

    Same recipe as training/encoder_modal.py: drop near-duplicates of the golden set, then
    `split_train_val`. Near-duplicates of the 1,000-document LLM sample are dropped after the
    split, so the validation documents stay the same as the encoder's. Positions refer to the
    returned `texts` / `types`.
    """
    golden_leaks = leaking_positions(texts, golden_texts)
    keep = [i for i in range(len(texts)) if i not in golden_leaks]
    texts, types = [texts[i] for i in keep], [types[i] for i in keep]
    train, val = split_train_val(types)
    llm_leaks = leaking_positions(texts, llm_texts)
    return dict(texts=texts, types=types, train=[i for i in train if i not in llm_leaks], val=val,
                dropped_golden=len(golden_leaks), dropped_llm_sample=len(set(train) & llm_leaks))


def load_split(golden_path: Path = GOLDEN_PATH) -> dict:
    """Download the dataset and build the split. `labels` is the 60-class list in the served order."""
    from datasets import load_dataset

    ds = load_dataset(DATASET)
    train = ds["train"].shuffle(seed=SEED)  # the encoder's order
    texts, types = list(train["generated_text"]), list(train["document_type"])
    golden = [json.loads(line) for line in golden_path.read_text(encoding="utf-8").splitlines()]
    llm_sample = ds["test"].shuffle(seed=SEED).select(range(1000))["generated_text"]
    out = split_positions(texts, types, [d["text"] for d in golden], list(llm_sample))
    out["labels"] = label_list(list(ds["train"]["document_type"]))
    out["golden"] = golden
    return out


def percentiles(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    return dict(p50=pick(0.5), p90=pick(0.9), p95=pick(0.95), p99=pick(0.99), max=ordered[-1])


def check_chat_format(tokenizer, doc: str, label: str, labels: list[str]) -> list[str]:
    """Problems with how the chat template renders one example (empty list = fine)."""
    problems = []
    prompt_msgs = messages(doc, labels)
    prompt = tokenizer.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False)
    full = tokenizer.apply_chat_template(sft_example(doc, label, labels)["messages"], tokenize=False)
    completion = answer(label) + "<|im_end|>\n"
    if not full.endswith(completion):
        problems.append(f"example does not end with the answer: ...{full[-60:]!r}")
    if not full.startswith(prompt):
        problems.append("the prompt (what vLLM renders) is not a prefix of the full example")
    elif full[len(prompt):] != completion:
        problems.append(f"text after the prompt is {full[len(prompt):]!r}, expected {completion!r}")
    return problems


def check_loss_mask(tokenizer, example: dict) -> list[str]:
    """Problems with the tokens and labels of one example (empty list = fine)."""
    problems = []
    tok = tokenize_example(tokenizer, example, max_len=10**6)
    full = tokenizer.apply_chat_template(example["messages"], tokenize=False)
    if tok["input_ids"] != tokenizer(full, add_special_tokens=False)["input_ids"]:
        problems.append("prompt + completion ids differ from tokenizing the full template")
    trained = [t for t, y in zip(tok["input_ids"], tok["labels"]) if y != IGNORE]
    expected = example["messages"][-1]["content"] + "<|im_end|>\n"
    if tokenizer.decode(trained) != expected:
        problems.append(f"trained tokens decode to {tokenizer.decode(trained)!r}, expected {expected!r}")
    if any(y != t for t, y in zip(tok["input_ids"], tok["labels"]) if y != IGNORE):
        problems.append("a label differs from its input id")
    return problems


def check_prompt_tokens(tokenizer, golden: list[dict], labels: list[str]) -> tuple[int, int]:
    """(matching, total) golden documents whose rendered prompt has the token count vLLM reported."""
    reported = {r["id"]: r["prompt_tokens"] for line in GOLDEN_PREDICTIONS.read_text().splitlines()
                if (r := json.loads(line))["error"] is None}
    by_id = {d["id"]: d for d in golden}
    same = 0
    for i, n in reported.items():
        prompt = tokenizer.apply_chat_template(messages(by_id[i]["text"], labels),
                                               add_generation_prompt=True, tokenize=False)
        same += len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) == n
    return same, len(reported)


def stats(k: int) -> int:
    """Print class counts and token lengths for the k-per-class sample; return a process exit code."""
    from transformers import AutoTokenizer

    data = load_split()
    texts, types, labels = data["texts"], data["types"], data["labels"]
    print(f"train documents {len(texts)} after dropping {data['dropped_golden']} near-duplicates of the "
          f"golden set; train {len(data['train'])} (dropped {data['dropped_llm_sample']} near-duplicates "
          f"of the LLM sample), validation {len(data['val'])}")
    assert len(labels) == 60, f"expected 60 classes, got {len(labels)}"

    pool = data["train"]
    chosen = [pool[j] for j in per_class_sample([types[i] for i in pool], k)]
    counts = defaultdict(int)
    for i in chosen:
        counts[types[i]] += 1
    sizes = sorted(counts.values())
    short = {c: n for c, n in counts.items() if n < k}
    print(f"\nk={k}: {len(chosen)} examples, {len(counts)} classes; per class min {sizes[0]}, "
          f"median {statistics.median(sizes):.0f}, max {sizes[-1]}; {len(short)} classes below k {short or ''}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    rendered = [tokenizer.apply_chat_template(sft_example(texts[i], types[i], labels)["messages"],
                                              tokenize=False) for i in chosen]
    lengths = [len(ids) for ids in tokenizer(rendered, add_special_tokens=False)["input_ids"]]
    print("example length in tokens:", percentiles(lengths))
    print(f"-> p95 = {percentiles(lengths)['p95']}: use it to set max_seq_length in step 2")

    print("\nchecks")
    failed = 0
    problems = [p for i in chosen[:200] for p in check_chat_format(tokenizer, texts[i], types[i], labels)]
    print(f"  chat format (answer last, prompt is a prefix) on 200 examples: "
          f"{'ok' if not problems else problems[:3]}")
    failed += bool(problems)
    problems = [p for i in chosen[:200]
                for p in check_loss_mask(tokenizer, sft_example(texts[i], types[i], labels))]
    print(f"  loss only on answer + <|im_end|> + newline, ids equal the full template: "
          f"{'ok' if not problems else problems[:3]}")
    failed += bool(problems)
    longest = max(lengths)
    print(f"  longest example {longest} tokens, max_seq_length {MAX_SEQ_LENGTH}: "
          f"{'ok' if longest <= MAX_SEQ_LENGTH else 'TOO LONG'}")
    failed += longest > MAX_SEQ_LENGTH
    same, total = check_prompt_tokens(tokenizer, data["golden"], labels)
    print(f"  prompt token count equals what vLLM reported: {same}/{total} golden documents")
    failed += same != total
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k", type=int, default=100, help="documents per class")
    ap.add_argument("--stats", action="store_true", help="print class counts, token lengths and checks")
    args = ap.parse_args()
    if not args.stats:
        ap.error("nothing to do: pass --stats")
    return stats(args.k)


if __name__ == "__main__":
    sys.exit(main())
