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

    assert result["retrieval_attempts"] == 2
    assert result["rewrite_attempts"] == 1
    assert result["final_status"] == "insufficient_evidence"
    assert "insufficient" in result["answer"].lower()
    assert result["citations"] == []
