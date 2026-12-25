from langchain_core.documents import Document

from rag_app.retrieval.sparse import BM25LangChainRetriever, tokenize_multilingual


def test_multilingual_tokenizer_handles_english_and_chinese():
    cjk_text = "\u6df7\u5408\u68c0\u7d22"
    tokens = tokenize_multilingual(f"Hybrid retrieval {cjk_text}")
    assert "hybrid" in tokens
    assert "retrieval" in tokens
    assert "\u6df7\u5408" in tokens
    assert "\u5408\u68c0" in tokens


def test_bm25_retriever_returns_relevant_document_and_applies_filter():
    docs = [
        Document(
            page_content="Reciprocal rank fusion combines ranked retrieval lists.",
            metadata={"chunk_id": "a", "kind": "paper"},
        ),
        Document(
            page_content="A cooking recipe explains how to bake bread.",
            metadata={"chunk_id": "b", "kind": "recipe"},
        ),
    ]
    retriever = BM25LangChainRetriever(documents=docs, k=2, metadata_filter={"kind": "paper"})
    results = retriever.invoke("reciprocal rank fusion")
    assert [doc.metadata["chunk_id"] for doc in results] == ["a"]


def test_chinese_tokenizer_keeps_single_character_terms():
    cjk_text = "\u68c0\u7d22"
    tokens = tokenize_multilingual(cjk_text)
    assert "\u68c0" in tokens
    assert "\u7d22" in tokens
    assert cjk_text in tokens


def test_common_terms_with_zero_bm25_score_do_not_return_arbitrary_documents():
    docs = [
        Document(page_content="alpha beta", metadata={"chunk_id": "a"}),
        Document(page_content="alpha gamma", metadata={"chunk_id": "b"}),
    ]
    retriever = BM25LangChainRetriever(documents=docs, k=2)
    # Corpus-wide query terms contain no ranking signal and must not return arbitrary docs.
    assert retriever.invoke("alpha") == []


def test_sparse_candidate_is_retained_even_when_bm25_score_is_zero():
    docs = [
        Document(page_content="unique concept alpha", metadata={"chunk_id": "a"}),
        Document(page_content="different concept beta", metadata={"chunk_id": "b"}),
    ]
    retriever = BM25LangChainRetriever(documents=docs, k=2)
    # With two documents, rank-bm25 can assign IDF=0 to a term present in only
    # one document. The posting-list match still carries a useful retrieval signal.
    assert [doc.metadata["chunk_id"] for doc in retriever.invoke("unique")] == ["a"]


def test_single_document_corpus_can_return_a_matching_bm25_result():
    docs = [
        Document(page_content="Qwen embedding model architecture", metadata={"chunk_id": "only"})
    ]
    retriever = BM25LangChainRetriever(documents=docs, k=3)

    assert [
        doc.metadata["chunk_id"]
        for doc in retriever.invoke("Qwen embedding unknown-term")
    ] == ["only"]
    assert retriever.invoke("unrelated astronomy question") == []
