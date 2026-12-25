
from rag_app.application import RAGApplication


class DummyStore:
    def __init__(self, has_documents: bool):
        self.documents_available = has_documents
        self.persisted = False

    def has_documents(self):
        return self.documents_available

    def persist_embedding_contract(self):
        self.persisted = True


class DummyGraph:
    def __init__(self, result=None):
        self.result = result or {"answer": "ok"}
        self.calls = []

    def invoke(self, state):
        self.calls.append(state)
        return self.result


def test_reranker_is_loaded_lazily_after_documents_are_ingested(monkeypatch):
    import rag_app.application as application_module

    created = []

    class FakeReranker:
        def __init__(self, settings):
            created.append(settings)

    replacement_graph = DummyGraph()
    graph_calls = []

    def fake_build_graph(**kwargs):
        graph_calls.append(kwargs)
        return replacement_graph

    monkeypatch.setattr(application_module, "CrossEncoderRerankerService", FakeReranker)
    monkeypatch.setattr(application_module, "build_rag_graph", fake_build_graph)

    store = DummyStore(has_documents=False)
    original_graph = DummyGraph()
    app = RAGApplication(
        settings=object(),
        embeddings=object(),
        store=store,
        ingestion=object(),
        retriever=object(),
        llm=object(),
        reranker=None,
        graph=original_graph,
        reranker_requested=True,
    )

    # The model is not loaded while the index is empty.
    app._ensure_reranker()
    assert created == []
    assert app.graph is original_graph

    # Once ingestion populates Chroma, the first query builds the reranker-backed graph.
    store.documents_available = True
    result = app.query("test question")

    assert result == {"answer": "ok"}
    assert len(created) == 1
    assert app.reranker is not None
    assert app.graph is replacement_graph
    assert graph_calls[0]["reranker"] is app.reranker
    assert replacement_graph.calls == [{"query": "test question"}]
    assert store.persisted is True


def test_disabled_reranker_is_never_loaded(monkeypatch):
    import rag_app.application as application_module

    def unexpected_reranker(*args, **kwargs):
        raise AssertionError("Reranker should remain disabled")

    monkeypatch.setattr(
        application_module, "CrossEncoderRerankerService", unexpected_reranker
    )
    app = RAGApplication(
        settings=object(),
        embeddings=object(),
        store=DummyStore(has_documents=True),
        ingestion=object(),
        retriever=object(),
        llm=object(),
        reranker=None,
        graph=DummyGraph(),
        reranker_requested=False,
    )

    app._ensure_reranker()
    assert app.reranker is None
