from router.check_traces import summarize


def obs(trace, name, parent=None, **kw):
    return dict(traceId=trace, name=name, parentObservationId=parent, metadata={"attributes.doc.id": trace}, **kw)


def test_summarize_counts_traces_and_checks_escalated_ones():
    o = [obs("a", "route"), obs("a", "encoder", "r"), obs("a", "decision", "r"),
         obs("b", "route"), obs("b", "encoder", "r"), obs("b", "llm", "r", model="qwen-sft", inputUsage=700,
                                                         outputUsage=8, totalCost=1e-5, latency=0.7),
         obs("b", "decision", "r"), obs("c", "route"), obs("c", "llm", "r", model="qwen-sft", inputUsage=0)]
    s = summarize(o)
    assert (s["traces"], s["escalated"], s["escalated_with_model_tokens_cost"]) == (3, 2, 1)
    assert s["spans_per_trace"] == [2, 3, 4]
