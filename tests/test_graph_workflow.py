from rag_app.config.settings import Settings
from rag_app.graph.workflow import build_rag_graph


class EmptyRetriever:
    def invoke(self, query):
        return []


def test_graph_uses_real_stategraph_and_stops_without_evidence():
    settings = Settings(_env_file=None, max_query_rewrites=1, reranker_enabled=False)
    graph = build_rag_graph(
        settings=settings,
        retriever=EmptyRetriever(),
        llm=None,
        reranker=None,
    )

    result = graph.invoke({"query": "What are the findings?"})

    # With no LLM there is no query-rewrite capability, so the graph must not
    # repeat the exact same search and waste an ingestion-only execution cycle.
    assert result["retrieval_attempts"] == 1
    assert result["rewrite_attempts"] == 0
    assert result["final_status"] == "insufficient_evidence"
    assert "insufficient" in result["answer"].lower()
    assert result["citations"] == []


def test_empty_collection_disables_rewrite_even_when_llm_is_configured():
    class CountingLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages):
            self.calls += 1
            raise AssertionError("query rewrite must not run for an empty corpus")

    settings = Settings(_env_file=None, max_query_rewrites=1, reranker_enabled=False)
    llm = CountingLLM()
    graph = build_rag_graph(
        settings=settings,
        retriever=EmptyRetriever(),
        llm=llm,
        reranker=None,
        allow_query_rewrites=False,
    )

    result = graph.invoke({"query": "What are the findings?"})

    assert result["retrieval_attempts"] == 1
    assert result["final_status"] == "insufficient_evidence"
    assert llm.calls == 0


def test_empty_index_short_circuits_before_vector_store_retriever():
    class MustNotBeCalledRetriever:
        def invoke(self, _query):
            raise AssertionError("empty indexes must not call Chroma retrieval")

    settings = Settings(_env_file=None, max_query_rewrites=1, reranker_enabled=False)
    graph = build_rag_graph(
        settings=settings,
        retriever=MustNotBeCalledRetriever(),
        llm=None,
        reranker=None,
        allow_query_rewrites=False,
        has_documents=lambda: False,
    )

    result = graph.invoke({"query": "What evidence is available?"})

    assert result["retrieval_attempts"] == 1
    assert result["retrieved_docs"] == []
    assert result["final_status"] == "insufficient_evidence"
    assert result["retrieval_error"] == ""
