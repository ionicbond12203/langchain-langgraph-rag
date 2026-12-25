from langchain_core.cross_encoders import BaseCrossEncoder
from langchain_core.documents import Document

from rag_app.config.settings import Settings
from rag_app.retrieval.reranker import CrossEncoderRerankerService


class FixedScoreCrossEncoder(BaseCrossEncoder):
    def score(self, text_pairs):
        return [0.2, 0.9, 0.5][: len(text_pairs)]


def test_reranker_sorts_candidates_and_respects_final_top_k():
    settings = Settings(_env_file=None, final_top_k=2, reranker_min_score=0.4)
    service = CrossEncoderRerankerService(settings, model=FixedScoreCrossEncoder())
    docs = [
        Document(page_content=f"candidate {i}", metadata={"chunk_id": str(i)})
        for i in range(3)
    ]

    ranked = service.rerank("query", docs)

    assert [doc.metadata["chunk_id"] for doc in ranked] == ["1", "2"]
    assert ranked[0].metadata["reranker_score"] == 0.9
    assert service.score_sufficient(ranked) is True


def test_reranker_score_threshold_can_fail_closed():
    settings = Settings(_env_file=None, final_top_k=2, reranker_min_score=0.95)
    service = CrossEncoderRerankerService(settings, model=FixedScoreCrossEncoder())
    docs = [Document(page_content="candidate", metadata={"chunk_id": "a"})]

    ranked = service.rerank("query", docs)

    assert service.score_sufficient(ranked) is False
