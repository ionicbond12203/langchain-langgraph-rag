# Retrieval-Augmented Generation Notes

## Abstract
Retrieval-Augmented Generation (RAG) retrieves relevant external evidence before a language model generates an answer. The retrieved passages provide a traceable knowledge source and can reduce unsupported answers when the system validates evidence.

## Introduction
A basic RAG system has an ingestion path and a query path. The ingestion path loads documents, preserves source metadata, splits the text into chunks, generates embeddings, and writes the vectors to a persistent vector store. The query path embeds the user question, retrieves candidate chunks, reranks them, assembles context, and asks a language model to answer from the evidence.

## Methodology
Dense retrieval uses vector similarity to find semantically related passages. Sparse retrieval uses term matching, such as BM25, to find lexical matches. Hybrid retrieval combines dense and sparse rankings. Reciprocal Rank Fusion (RRF) combines ranked lists using rank positions rather than comparing incompatible raw similarity scores.

## Reranking
A Cross-Encoder reads the query and each candidate passage together and assigns a relevance score. A reranker is typically applied after retrieving a larger candidate set and before selecting the final context. CPU inference is a practical baseline when a dedicated NVIDIA GPU is unavailable.

## Evaluation
Recall@K measures how many known relevant passages appear in the first K results. Precision@K measures the fraction of the first K results that are relevant. Mean Reciprocal Rank (MRR) rewards relevant passages appearing near the top. nDCG@K rewards rankings that place relevant passages earlier. Answer faithfulness should be audited against the retrieved evidence and must not be inferred from retrieval similarity alone.

## Limitations
Text extraction does not recover text from scanned-image-only PDF pages. Such PDFs need an OCR/document-parsing stage before indexing. Reranker score thresholds are model-specific and should be calibrated on a labeled evaluation dataset.

## Conclusion
A reliable RAG system requires reproducible ingestion, source metadata, a compatible embedding contract, hybrid retrieval, optional reranking, evidence-gated generation, and repeatable evaluation. It should decline to answer when the indexed documents do not contain sufficient evidence.
