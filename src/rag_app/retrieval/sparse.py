"""BM25 sparse retrieval adapter backed by the rank-bm25 implementation."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, PrivateAttr
from rank_bm25 import BM25Okapi

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize Latin terms and produce character bigrams for contiguous CJK text.

    This lightweight tokenizer avoids requiring an extra NLP runtime. It is intentionally
    replaceable; domain-specific Chinese segmentation can be introduced after evaluation.
    """
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.findall(text.lower()):
        if re.fullmatch(r"[\u3400-\u4dbf\u4e00-\u9fff]+", match):
            if len(match) == 1:
                tokens.append(match)
            else:
                # Character unigrams improve recall for short Chinese queries; bigrams
                # preserve more specific adjacent-term matches without a heavy tokenizer.
                tokens.extend(match)
                tokens.extend(match[index : index + 2] for index in range(len(match) - 1))
        else:
            tokens.append(match)
    return tokens


def _matches_filter(metadata: dict[str, Any], filter_value: dict[str, Any] | None) -> bool:
    if not filter_value:
        return True
    for key, expected in filter_value.items():
        if key == "$and" and isinstance(expected, list):
            if not all(_matches_filter(metadata, item) for item in expected):
                return False
        elif key == "$or" and isinstance(expected, list):
            if not any(_matches_filter(metadata, item) for item in expected):
                return False
        elif isinstance(expected, dict):
            actual = metadata.get(key)
            for operator, operand in expected.items():
                if operator == "$eq" and actual != operand:
                    return False
                if operator == "$ne" and actual == operand:
                    return False
                if operator == "$in" and actual not in operand:
                    return False
                if operator == "$nin" and actual in operand:
                    return False
                if operator == "$gt" and not (actual is not None and actual > operand):
                    return False
                if operator == "$gte" and not (actual is not None and actual >= operand):
                    return False
                if operator == "$lt" and not (actual is not None and actual < operand):
                    return False
                if operator == "$lte" and not (actual is not None and actual <= operand):
                    return False
                if operator == "$contains" and (actual is None or operand not in actual):
                    return False
        elif metadata.get(key) != expected:
            return False
    return True


class BM25LangChainRetriever(BaseRetriever):
    """LangChain BaseRetriever adapter around rank-bm25's BM25Okapi implementation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document]
    k: int = 12
    metadata_filter: dict[str, Any] | None = None

    _bm25: BM25Okapi | None = PrivateAttr(default=None)
    _tokenized_documents: list[list[str]] = PrivateAttr(default_factory=list)
    _document_frequency: dict[str, int] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: Any) -> None:
        del context
        self._tokenized_documents = [
            tokenize_multilingual(doc.page_content) for doc in self.documents
        ]
        for tokens in self._tokenized_documents:
            for token in set(tokens):
                self._document_frequency[token] = self._document_frequency.get(token, 0) + 1
        non_empty = [tokens for tokens in self._tokenized_documents if tokens]
        if non_empty:
            self._bm25 = BM25Okapi(self._tokenized_documents)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        del run_manager
        query_tokens = tokenize_multilingual(query)
        if not query_tokens or self._bm25 is None:
            return []
        # rank-bm25 applies an epsilon floor to negative IDF values, so terms that
        # occur in every document can otherwise receive a tiny positive score.
        # Exclude corpus-wide terms from the query to avoid arbitrary matches.
        corpus_size = len(self.documents)
        if corpus_size == 1:
            # In a single-document corpus every matching term is, by definition,
            # corpus-wide. Keep the query terms; the posting-list intersection
            # below still prevents unrelated queries from returning that document.
            discriminative_tokens = [
                token for token in query_tokens if self._document_frequency.get(token, 0) > 0
            ]
        else:
            discriminative_tokens = [
                token
                for token in query_tokens
                if 0 < self._document_frequency.get(token, 0) < corpus_size
            ]
        if not discriminative_tokens:
            return []
        scores = self._bm25.get_scores(discriminative_tokens)
        ranked = sorted(
            (
                (float(score), index, document)
                for index, (score, document) in enumerate(zip(scores, self.documents, strict=False))
                if _matches_filter(document.metadata, self.metadata_filter)
                and set(discriminative_tokens).intersection(self._tokenized_documents[index])
            ),
            key=lambda row: row[0],
            reverse=True,
        )
        return [document for _, _, document in ranked[: self.k]]
