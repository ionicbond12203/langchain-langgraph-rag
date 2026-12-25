import pytest

from rag_app.config.settings import Settings
from rag_app.embeddings.lm_studio import LMStudioQwen3Embeddings


class FakeEmbeddingClient:
    def __init__(self, dimensions=3):
        self.dimensions = dimensions
        self.document_batches = []
        self.queries = []

    def embed_documents(self, texts):
        self.document_batches.append(list(texts))
        return [[float(len(text)), 1.0, 2.0][: self.dimensions] for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 2.0, 3.0][: self.dimensions]


def test_document_embedding_is_batched_and_unprefixed():
    settings = Settings(_env_file=None, embedding_batch_size=2)
    fake = FakeEmbeddingClient()
    adapter = LMStudioQwen3Embeddings(settings, client=fake)

    vectors = adapter.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    assert len(vectors) == 5
    assert [len(batch) for batch in fake.document_batches] == [2, 2, 1]
    assert fake.document_batches[0] == ["a", "bb"]
    assert adapter.dimension == 3


def test_query_instruction_uses_qwen3_format():
    settings = Settings(_env_file=None, embedding_query_instruction="Find evidence for the query.")
    fake = FakeEmbeddingClient()
    adapter = LMStudioQwen3Embeddings(settings, client=fake)

    adapter.embed_query("What is RRF?")

    assert fake.queries == ["Instruct: Find evidence for the query.\nQuery: What is RRF?"]


def test_embedding_dimension_mismatch_is_rejected():
    settings = Settings(_env_file=None, embedding_expected_dimension=4)
    adapter = LMStudioQwen3Embeddings(settings, client=FakeEmbeddingClient(dimensions=3))
    with pytest.raises(RuntimeError, match="dimension mismatch"):
        adapter.embed_query("question")
