import pytest

from eval.report import comparison_table
from serving.cost_analysis import ENCODER_CPU_CORES, MODAL_CPU_CORE_PER_S, MODAL_L4_PER_S, cost_usd
from training.modal_env import CPU_CORES


def rec(model: str, i: int, **kw) -> dict:
    return dict(id=i, model=model, gold="A", pred="A", correct=True, confidence=0.9, started_at=100.0 + i,
                latency_s=0.1, prompt_tokens=None, completion_tokens=None, error=None, **kw)


def test_encoder_cost_uses_batched_gpu_seconds_not_wall_time():
    recs = [rec("encoder", i, gpu_s=0.01) for i in range(100)]  # 1 s of L4 for 100 docs
    expected = (MODAL_L4_PER_S + ENCODER_CPU_CORES * MODAL_CPU_CORE_PER_S) * 1.0
    assert cost_usd(recs, "encoder") == pytest.approx(expected)


def test_encoder_cpu_cores_match_the_deployed_container():
    assert ENCODER_CPU_CORES == CPU_CORES


def test_comparison_table_has_a_row_per_model():
    preds = {"qwen": [rec("qwen", i) for i in range(10)],
             "encoder": [rec("encoder", i, gpu_s=0.01) for i in range(10)],
             "openai": [rec("openai", i) | dict(prompt_tokens=500, completion_tokens=6) for i in range(10)]}
    table = comparison_table(preds, ["A"])
    assert table.count("\n| ") >= 5 and "xlm-roberta" in table
