"""Cost of one routed request, in USD. Pure functions; prices come from serving/cost_analysis.py."""
from serving.cost_analysis import OPENAI_PRICES, router_per_s

# qwen-sft cost per escalated document: the vLLM run on the 1,000-document sample, wall time x L4 price,
# so the cost of a fully busy server (eval/cascade.py per_doc_cost; 2026-12-17). An idle server costs more.
SELF_HOSTED_USD_PER_DOC = {"qwen-sft": 1.8617e-05}


def llm_cost(model: str, prompt_tokens: int | None, completion_tokens: int | None) -> float:
    if model in OPENAI_PRICES:
        p = OPENAI_PRICES[model]
        return ((prompt_tokens or 0) * p["input"] + (completion_tokens or 0) * p["output"]) / 1e6
    return SELF_HOSTED_USD_PER_DOC[model]


def request_cost(encoder_s: float, llm_model: str | None = None, prompt_tokens: int | None = None,
                 completion_tokens: int | None = None) -> float:
    """Router container seconds spent on the encoder, plus the LLM call if there was one."""
    cost = encoder_s * router_per_s()
    if llm_model is not None:
        cost += llm_cost(llm_model, prompt_tokens, completion_tokens)
    return cost
