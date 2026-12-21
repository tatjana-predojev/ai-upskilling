from router.client import auth_headers, parity, summarize


def test_auth_headers_split_the_proxy_token():
    h = auth_headers("wk-abc.ws-def")
    assert h == {"Authorization": "Bearer wk-abc.ws-def", "Modal-Key": "wk-abc", "Modal-Secret": "ws-def"}
    assert auth_headers(None) == {}


def test_summarize_counts_decisions_and_percentiles():
    recs = [dict(id=str(i), status=200, wall_s=0.1 * (i + 1), latency_ms=50.0, cost_usd=0.001, decision="route")
            for i in range(10)] + [dict(id="x", status=500, wall_s=1.0)]
    s = summarize(recs)
    assert (s["n"], s["ok"], s["decisions"]["route"]) == (11, 10, 10)
    assert abs(s["usd_per_1k"] - 1.0) < 1e-9 and s["p95_ms"] > s["p50_ms"]


def test_parity_of_a_log_that_copies_the_cache_is_perfect():
    from eval.cascade import load_aligned, simulate
    from router.policy import T_ENCODER, T_LLM, TRUST_AGREEMENT

    enc, llm = load_aligned("encoder", "golden_v1"), load_aligned("qwen-sft", "golden_v1")
    log = []
    for e, m, o in zip(enc, llm, simulate(enc, llm, T_ENCODER, T_LLM, TRUST_AGREEMENT), strict=True):
        log.append(dict(id=str(e["id"]), error=None, encoder_label=e["pred"], decision=o.route, label=o.label,
                        llm_label=m["pred"] if o.escalated else None))
    p = parity(log)
    assert p["n"] == 300 and p["encoder_label_match"] == 1.0 and p["decision_match"] == 1.0


def test_uncertain_first_puts_low_confidence_documents_first_and_keeps_the_rest_in_order():
    from router.client import uncertain_first

    docs = [dict(id=i) for i in range(5)]
    conf = {0: 0.99, 1: 0.5, 2: 0.97, 3: 0.2, 4: 0.95}
    assert [d["id"] for d in uncertain_first(docs, conf, 0.9)] == [1, 3, 0, 2, 4]
