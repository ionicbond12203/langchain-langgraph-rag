from langchain_core.documents import Document

from rag_app.retrieval.sparse import BM25LangChainRetriever, tokenize_multilingual


def test_multilingual_tokenizer_handles_english_and_chinese():
    tokens = tokenize_multilingual("Hybrid retrieval 混合检索")
    assert "hybrid" in tokens
    assert "retrieval" in tokens
    assert "混合" in tokens
    assert "合检" in tokens


def test_bm25_retriever_returns_relevant_document_and_applies_filter():
    docs = [
        Document(page_content="Reciprocal rank fusion combines ranked retrieval lists.", metadata={"chunk_id": "a", "kind": "paper"}),
        Document(page_content="A cooking recipe explains how to bake bread.", metadata={"chunk_id": "b", "kind": "recipe"}),
    ]
    retriever = BM25LangChainRetriever(documents=docs, k=2, metadata_filter={"kind": "paper"})
    results = retriever.invoke("reciprocal rank fusion")
    assert [doc.metadata["chunk_id"] for doc in results] == ["a"]
