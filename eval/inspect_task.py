"""The golden-set evaluation as an Inspect AI task. Same prompt, schema and decoding as eval/report.py.

    uv run --group inspect inspect eval eval/inspect_task.py --model openai/gpt-4.1-mini
    uv run --group inspect inspect eval eval/inspect_task.py --model openai-api/modal/qwen
    uv run --group inspect inspect view          # browse the logs in logs/
    uv run --group inspect eval/inspect_compare.py

Qwen goes through Inspect's OpenAI-compatible provider: for the service name "modal", Inspect reads the
address from MODAL_BASE_URL and the key from MODAL_API_KEY. It builds the model before it loads this file,
so export them in the shell first (Modal URL as in serving/client_classifier.py, key = MODAL_PROXY_TOKEN):

    set -a; . ./.env; set +a
    export MODAL_API_KEY="$MODAL_PROXY_TOKEN" MODAL_BASE_URL=https://<modal-url>/v1

The encoder is not a generative model, so it stays outside Inspect.
"""

import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig, ResponseSchema
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate, system_message
from inspect_ai.util import JSONSchema

from serving.client_classifier import messages

GOLDEN = Path(__file__).resolve().parent.parent / "data" / "golden_v1.jsonl"  # Inspect runs from eval/
MAX_CHARS = 12000  # documents are cut here in serving/client_classifier.py too


def parse_label(completion: str) -> str | None:
    """The label of a {"label": ...} answer, or None if it is not valid JSON of that shape."""
    try:
        label = json.loads(completion)["label"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return label if isinstance(label, str) else None


def label_schema(labels: list[str]) -> ResponseSchema:
    """Strict JSON schema restricting the answer to one label, like response_format() in client_classifier."""
    return ResponseSchema(
        name="classification", strict=True,
        json_schema=JSONSchema(type="object", required=["label"], additionalProperties=False,
                               properties={"label": JSONSchema(type="string", enum=labels)}))


@scorer(metrics=[accuracy(), stderr()])
def exact_label():
    async def score(state: TaskState, target: Target) -> Score:
        label = parse_label(state.output.completion)
        return Score(value=CORRECT if label == target.text else INCORRECT, answer=label,
                     explanation=None if label else f"not a valid answer: {state.output.completion!r}")
    return score


@task
def golden_routing(golden: str = str(GOLDEN)) -> Task:
    docs = [json.loads(line) for line in Path(golden).read_text(encoding="utf-8").splitlines()]
    labels = sorted({d["document_type"] for d in docs})
    samples = [Sample(id=d["id"], input=d["text"][:MAX_CHARS], target=d["document_type"],
                      metadata={"language": d["language"]}) for d in docs]
    return Task(
        dataset=MemoryDataset(samples, name="golden_v1"),
        solver=[system_message(messages("", labels)[0]["content"]), generate()],
        scorer=exact_label(),
        config=GenerateConfig(temperature=0, max_tokens=50, response_schema=label_schema(labels),
                              max_connections=32),
    )
