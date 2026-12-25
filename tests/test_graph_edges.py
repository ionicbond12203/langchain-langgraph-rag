from rag_app.graph.edges import route_after_evidence, route_after_retrieval


def test_retrieval_errors_stop_without_spending_rewrite_attempts():
    state = {"retrieval_error": "Chroma is unavailable", "retrieved_docs": []}
    assert route_after_retrieval(state, max_rewrites=1) == "final"


def test_empty_retrieval_can_use_one_query_rewrite():
    state = {"retrieved_docs": [], "rewrite_attempts": 0}
    assert route_after_retrieval(state, max_rewrites=1) == "rewrite"
    assert route_after_retrieval({**state, "rewrite_attempts": 1}, max_rewrites=1) == "final"


def test_insufficient_reranked_evidence_can_retry_once():
    state = {"evidence_sufficient": False, "rewrite_attempts": 0}
    assert route_after_evidence(state, max_rewrites=1) == "rewrite"
    assert route_after_evidence({**state, "rewrite_attempts": 1}, max_rewrites=1) == "final"


def test_reranker_failure_is_fail_closed_without_rewriting():
    state = {
        "evidence_sufficient": False,
        "rewrite_attempts": 0,
        "reranking_error": "model load failed",
    }
    assert route_after_evidence(state, max_rewrites=1) == "final"


def test_evidence_validation_error_stops_without_rewrite():
    state = {
        "evidence_sufficient": False,
        "rewrite_attempts": 0,
        "evidence_validation_error": "OpenRouter timed out",
    }
    assert route_after_evidence(state, max_rewrites=1) == "final"
