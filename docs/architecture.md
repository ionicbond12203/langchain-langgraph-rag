# Architecture and component contracts

## Ingestion contract

Each source is loaded as one or more `langchain_core.documents.Document` values. Metadata fields:

- `document_id`: SHA-256 of the original file bytes.
- `source_filename`, `source_path`, `document_type`.
- `page_number`: 1-based for PDF; absent at Chroma persistence for non-PDF documents.
- `section_heading`, `section_id`.
- `chunk_id`, `chunk_index`, `section_chunk_index`.

`IngestionPipeline` owns an atomic JSON manifest mapping normalized source paths to document IDs and document IDs to chunk IDs plus source aliases. Reimporting the same path with identical bytes is a no-op. A changed file is indexed under its new content hash and its old chunk IDs are deleted after the new chunks are added. Multiple source paths with identical bytes share one vector representation; if the canonical alias is removed, metadata is rebound to an existing alias through the public Chroma update API, or orphaned vectors are removed if every alias is missing.

## Embedding contract

The only runtime embedding endpoint is LM Studio's local OpenAI-compatible `/v1/embeddings`. The adapter uses `langchain_openai.OpenAIEmbeddings`, disables token-array input handling for non-OpenAI servers, requests float output, batches document texts, and validates vector count/dimension. Query text is formatted as:

`Instruct: {query_instruction}\nQuery: {query}`

Document text is passed unchanged. The embedding contract JSON records model ID, local base URL, vector dimension, and instruction. Existing indexes fail fast on model ID, endpoint, query-instruction, or dimension mismatch rather than mixing incompatible embedding contracts.

## Vector store and retrieval

- `ChromaStore` wraps `langchain_chroma.Chroma`; persistence is local.
- Dense retriever: `VectorStoreRetriever` backed by Chroma; optional metadata filter and similarity threshold.
- Sparse retriever: a small `BaseRetriever` adapter delegates ranking to `rank_bm25.BM25Okapi`.
- Hybrid retriever: `langchain_classic.retrievers.ensemble.EnsembleRetriever` performs weighted RRF. `chunk_id` is the de-duplication key.
- Candidate cap is applied after RRF; `FINAL_TOP_K` applies after reranking.

## Reranking

`SentenceTransformerCrossEncoder` implements the stable `langchain_core.cross_encoders.BaseCrossEncoder.score` interface. The default ranking path delegates to LangChain Classic `CrossEncoderReranker`. The underlying model is `BAAI/bge-reranker-v2-m3` and `device='cpu'` by default. Batch size and local cache folder are configurable. The reranker does not recalculate embeddings or alter the vector index. Raw Cross-Encoder scores are model-specific; `RERANKER_MIN_SCORE` is optional and must be calibrated by labeled evaluation.

## LangGraph control flow

```text
START
  -> query_analysis
  -> retrieval
      ├── candidates found -> reranking -> context_assembly -> evidence_validation
      │                                             ├── sufficient -> answer_generation -> final_response -> END
      │                                             └── insufficient ---------------------> final_response -> END
      └── no candidates -> query_rewriting -> retrieval (bounded by MAX_QUERY_REWRITES)
                            └── still none -> final_response -> END
```

Every node updates a typed `RAGState`. Retrieval failures become explicit state errors. Answer generation is never called when evidence validation fails. Query rewriting is bounded to avoid infinite loops.

## Citation contract

The generation context labels every passage with the real `chunk_id`, source filename, and PDF page number (when available). Structured output requires each factual claim to reference one or more chunk IDs. The node filters every proposed ID against actual context documents and builds displayed source/page values from retrieved metadata, never from model-supplied filenames or page numbers.

## Evaluation contract

The dataset supplies per-question `relevant_chunk_ids` or `relevant_sources`. Ranking metrics are computed on the actual hybrid candidates and the post-rerank order. Context relevance is precision against the supplied relevance labels. Answer faithfulness is an optional LLM judge result; failures remain null and are not assigned an artificial score.

## Deliberately deferred

- Parent-child retrieval: use chunk-level retrieval as a measurable baseline first. Add parent expansion only if the fixed evaluation set demonstrates insufficient context recall.
- OCR / layout-heavy PDF parsing: scanned PDFs without a text layer currently fail closed with an explicit empty-extraction error.
- FastAPI: deferred until CLI ingestion/query/evaluation pass on the target Windows machine.
