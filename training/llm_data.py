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
from collections import Counter, defaultdict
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


REWARD_CORRECT, REWARD_WRONG, REWARD_INVALID = 1.0, 0.0, -1.0  # docs/phase3.md, step 4


def reward(text: str, gold: str, labels: list[str]) -> float:
    """GRPO reward of one completion: 1 for the right label, 0 for a valid wrong one, -1 if invalid.

    Invalid means not JSON, no `label` key, or a label outside the list (`parse_answer` is the same
    rule the harness applies), so a model can't get 0 by producing garbage.
    """
    label = parse_answer(text, labels)
    if label is None:
        return REWARD_INVALID
    return REWARD_CORRECT if label == gold else REWARD_WRONG


def stopped_early(f1s: list[float]) -> bool:
    """Validation macro-F1 fell at two checks in a row (docs/phase3.md, step 4)."""
    return len(f1s) >= 3 and f1s[-1] < f1s[-2] < f1s[-3]


def completion_text(completion) -> str:
    """The text of one GRPO completion, as TRL passes it to a reward function.

    TRL gives a chat completion as `[{"role": "assistant", "content": ...}]`. vLLM is asked to keep
    the stop string so the model is rewarded for ending its answer, so a trailing `<|im_end|>` is
    cut off here; otherwise every answer would be invalid JSON.
    """
    text = completion[0]["content"] if isinstance(completion, list) else completion
    return text.removesuffix("<|im_end|>").strip()


def stack_lora(first: dict, second: dict) -> dict:
    """One LoRA adapter that adds `first` and `second`: the tensors are stacked, so the rank is r1 + r2.

    Values are numpy arrays under PEFT's names. `lora_A` is (r, in) and is stacked along rows,
    `lora_B` is (out, r) and is stacked along columns, so B @ A is B1 @ A1 + B2 @ A2 exactly. The
    two adapters must have the same alpha / r, because the scale is shared (see `stack_lora_config`).
    """
    import numpy as np

    if first.keys() != second.keys():
        raise ValueError("the two adapters have different tensors")
    out = {}
    for key, a in first.items():
        b = second[key]
        if ".lora_A." in key:
            out[key] = np.concatenate([a, b], axis=0)
        elif ".lora_B." in key:
            out[key] = np.concatenate([a, b], axis=1)
        else:
            raise ValueError(f"not a LoRA tensor: {key}")
    return out


def stack_lora_config(first: dict, second: dict) -> dict:
    """The adapter_config.json of `stack_lora`: r and alpha add up, so alpha / r is unchanged."""
    if first["lora_alpha"] * second["r"] != second["lora_alpha"] * first["r"]:
        raise ValueError("the adapters must have the same alpha / r to be stacked")
    if set(first["target_modules"]) != set(second["target_modules"]):  # PEFT saves them in set order
        raise ValueError("the adapters must target the same modules")
    return dict(first, r=first["r"] + second["r"], lora_alpha=first["lora_alpha"] + second["lora_alpha"])


def top_confused_pairs(gold: list[str], pred: list[str | None], n: int = 5) -> list[tuple[str, str]]:
    """The `n` most confused class pairs, each as a sorted (a, b) tuple, most errors first.

    A pair counts errors in both directions. Invalid predictions (None) are not a pair. Ties are
    broken alphabetically so the result is deterministic.
    """
    counts: Counter[tuple[str, str]] = Counter()
    for g, p in zip(gold, pred, strict=True):
        if p is not None and p != g:
            counts[(min(g, p), max(g, p))] += 1
    return [pair for pair, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def _round_robin(by_class: dict[str, list[int]], classes: list[str], count: int, seed: int) -> list[int]:
    """Up to `count` positions, one class at a time in turn, each class shuffled on its own."""
    queues = []
    for label in classes:
        queue = list(by_class.get(label, []))
        random.Random(f"{seed}:grpo:{label}").shuffle(queue)
        queues.append(queue)
    picked: list[int] = []
    while len(picked) < count and any(queues):
        for queue in queues:
            if queue and len(picked) < count:
                picked.append(queue.pop())
    return picked


def grpo_prompt_positions(labels: list[str], train: list[int], used: list[int],
                          pairs: list[tuple[str, str]], n: int = 2000, max_share: float = 0.5,
                          seed: int = SEED) -> list[int]:
    """Sorted positions of `n` GRPO prompts: train documents the SFT run did not use.

    `labels[pos]` is the class of position `pos`; `train` are the training positions and `used` the
    ones in the SFT sample. Documents of the classes in `pairs` make up `max_share` of the prompts
    (at most; fewer if those classes run out) and are spread evenly over those classes. The rest is
    spread evenly over the other classes. No position repeats, so "oversampling" means more
    different documents of the confused classes, not copies.
    """
    spent = set(used)
    by_class: dict[str, list[int]] = defaultdict(list)
    for pos in train:
        if pos not in spent:
            by_class[labels[pos]].append(pos)
    confused = sorted({c for pair in pairs for c in pair})
    others = sorted(set(by_class) - set(confused))
    over = _round_robin(by_class, confused, int(n * max_share), seed)
    rest = _round_robin(by_class, others, n - len(over), seed)
    return sorted(over + rest)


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
