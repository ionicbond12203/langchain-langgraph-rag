# LangChain + LangGraph RAG（Windows / Python 3.11）

這是一套模組化的本機文件 RAG 專案。**Embedding 固定使用本機 LM Studio 的 Qwen3 Embedding 8B；LLM 只透過 OpenRouter 進行回答生成。** 不使用 Ollama，也不使用雲端 Embedding Provider。

> 本專案要求 Python 3.11（`.python-version` 已固定為 3.11）。`pyproject.toml` 同時允許 3.12/3.13，以支援 CI 與其他環境測試；正式部署仍建議使用 Python 3.11。

## 1. 架構

```text
PDF / TXT / Markdown / DOCX
          │
          ▼
PyMuPDF / python-docx / UTF-8 loaders
          │  source filename, document_id, PDF page, document type
          ▼
Academic section-aware chunking
          │  RecursiveCharacterTextSplitter
          ▼
LM Studio: Qwen3 Embedding 8B (local /v1/embeddings)
          │  query-only Instruct + Query prefix; documents unprefixed
          ▼
Chroma persistent local collection
          │
          ├── Dense retriever ─────────────────┐
          │                                    │
          └── BM25 retriever (rank-bm25) ──────┤
                                               ▼
                                   LangChain EnsembleRetriever
                                      (weighted RRF fusion)
                                               │
                                               ▼
                                  Multilingual Cross-Encoder
                                     (CPU / BGE reranker)
                                               │
                                               ▼
                                    Context + Evidence Gate
                                               │
                                               ▼
                                     LangGraph StateGraph
                             query analysis / rewrite / retrieval /
                             rerank / context / evidence / generation
                                               │
                                               ▼
                               OpenRouter ChatOpenAI (cloud LLM)
                                               │
                                               ▼
                          Evidence-bound claims + source/page citations
```

### 架構決策

- **文件 Loader**：LangChain 官方文件目前將舊 `langchain-community` PDF loaders 標示為 unmaintained。此專案直接使用 PyMuPDF，並將結果轉成標準 LangChain `Document`；DOCX 使用 `python-docx`。這是為了保留頁碼與 heading metadata 的小型 Loader 層，不是重寫文件框架。
- **Chunking**：使用 `langchain-text-splitters` 的 `RecursiveCharacterTextSplitter`；額外的 Section Parser 只負責辨識 Academic Paper 常見標題。`chunk_size` / `chunk_overlap` 是字元數，不是 Token 數。
- **Embedding**：使用 LangChain `OpenAIEmbeddings` 作為 OpenAI-compatible transport，再包一層 `Embeddings` Adapter，僅加入 Qwen3 Query Instruction、批次控制和維度驗證。Document Embedding 不加 query instruction。
- **Chroma**：使用 `langchain-chroma` 的 `Chroma` VectorStore，持久化目錄在本機 `storage/chroma/`。另以 JSON manifest 記錄文件與 chunk IDs，方便 incremental update/delete。
- **BM25**：底層使用成熟的 `rank-bm25` `BM25Okapi`；只寫一個 `BaseRetriever` Adapter 讓它接入 LangChain。中文初始 Tokenizer 使用 CJK character bigrams，之後可依評估結果替換成領域 tokenizer。
- **RRF**：直接使用 `langchain-classic` 的 `EnsembleRetriever`，不自行實作 RRF。
- **Reranking**：Sentence Transformers `CrossEncoder` 透過 LangChain Core `BaseCrossEncoder` 介面呼叫，並由 LangChain `CrossEncoderReranker` 負責一般排序流程，預設 CPU。模型首次載入需要從 Hugging Face 下載，之後使用本機 cache。沒有假設 Intel Arc 可加速 PyTorch。
- **Parent-Child**：第一版不預設開啟 Parent-Child Store。應先以 Chunk-level Hybrid + Reranker 建立基線，再由 Evaluation Dataset 證明擴展 Parent Context 能改善 Recall / Context Relevance 後再加入，避免沒有證據的複雜化。
- **Evidence Gate**：沒有候選文件、文件數不足或配置的 reranker 分數門檻未達成時，不呼叫答案生成 LLM。預設門檻只保證有檢索候選，不宣稱已校準語意相關度；建議先用標註 Dataset 評估，再設定 `RERANKER_MIN_SCORE`。停用 reranker 時，Evidence Gate 主要依候選文件數判斷。模型輸出的 citations 會與實際 context 中的 `chunk_id` 比對；未檢索到的 chunk ID 會被丟棄。

## 2. 環境需求

- Windows 11 x64
- Python 3.11 x64
- PowerShell 7
- Visual Studio Code
- `uv`
- LM Studio 已安裝 `text-embedding-qwen3-embedding-8b`，本機 Server 開啟於 `http://localhost:1234/v1`
- OpenRouter API Key

## 3. 安裝

在 VS Code 開啟專案資料夾，PowerShell 進入專案根目錄：

```powershell
uv python pin 3.11
uv sync --extra rerank --group dev
Copy-Item .env.example .env
```

`--extra rerank` 會安裝 Sentence Transformers 和 CPU PyTorch 相依套件。若只想先測試 ingestion / retrieval，不下載 Cross-Encoder 依賴，可暫時使用 `uv sync --group dev`，並在 `.env` 設定 `RERANKER_ENABLED=false`。

第一次 `uv sync` 會解析相依套件並生成 `uv.lock`。將 `uv.lock` 納入 Git；之後其他環境可使用：

```powershell
uv sync --locked --extra rerank --group dev
```

## 4. 設定 `.env`

編輯 `.env`，最少設定 OpenRouter API Key：

```dotenv
OPENROUTER_API_KEY=你的_OpenRouter_API_Key
```

預設服務設定：

| 項目 | 預設值 |
|---|---|
| LM Studio Base URL | `http://localhost:1234/v1` |
| Embedding Model | `text-embedding-qwen3-embedding-8b` |
| OpenRouter Base URL | `https://openrouter.ai/api/v1` |
| LLM Model | `qwen/qwen4-35b-a3b` |
| Chroma Directory | `storage/chroma/` |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| Reranker Device | `cpu` |
| Reranker Cache | `models/cross_encoder/` |

不用在程式碼中放 API Key。`.env` 已加入 `.gitignore`。Cross-Encoder 模型快取目錄可透過 `RERANKER_CACHE_DIR` 設定；預設會放在專案 `models/cross_encoder/`，該目錄不會加入 Git。若要固定評估所用的模型 checkpoint，可用 `RERANKER_REVISION` 指定 Hugging Face commit/tag。

### Qwen3 Query Instruction

預設 Query 格式：

```text
Instruct: Given a user question, retrieve relevant passages from the indexed documents that help answer the question.
Query: <使用者問題>
```

Document 內容不加 `Instruct:` / `Query:` 前綴。若要修改 Instruction，請在 `.env` 更新 `EMBEDDING_QUERY_INSTRUCTION`。已建立索引時，不應任意更換 Embedding Model、LM Studio endpoint 或 Query Instruction；專案會將這些設定與輸出維度寫入 `storage/embedding_contract.json`，若不一致會停止載入，避免不同嵌入設定在同一 Collection 中混用。

## 5. 檢查服務連線

檢查設定與建立本機目錄（不呼叫模型）：

```powershell
uv run rag-doctor
```

測試 LM Studio Query / Document Embedding，並確認兩者維度一致：

```powershell
uv run rag-smoke
```

同時測試 OpenRouter Chat Completion：

```powershell
uv run rag-smoke --llm
```

`rag-smoke --llm` 會產生一次真實 API 請求，可能計入 OpenRouter 用量。

## 6. 文件匯入與索引

把文件放入 `data/documents/`，支援：

- PDF（每頁獨立保留 1-based PDF page number）
- TXT
- Markdown
- DOCX

匯入目錄：

```powershell
uv run rag-ingest .\data\documents
```

匯入單一文件：

```powershell
uv run rag-ingest .\data\documents\paper.pdf
```

刪除已索引來源：

```powershell
uv run rag-ingest .\data\documents\paper.pdf --delete
```

同一來源、內容未變更會回報 `unchanged`，不重複建立 chunk。內容變更後重新匯入會新增新版本 chunk，並刪除 manifest 中舊版本的 chunk IDs。相同內容的不同路徑會視為同一文件並共用一組向量；當原始來源路徑被刪除，系統會用仍存在的別名更新 Chunk 的來源 metadata，避免 citations 指向已移除的檔名。

**PDF 限制**：目前使用文字抽取，不包含 OCR。純掃描圖片型 PDF 若無文字層，會被視為無可抽取文字，需要先 OCR / Document Parsing 後再匯入。

## 7. 提問

```powershell
uv run rag-query "What are the main contributions of this paper?"
```

只檢索 PDF：

```powershell
uv run rag-query "What is the methodology?" --filter '{"document_type":"pdf"}'
```

暫時略過 Cross-Encoder：

```powershell
uv run rag-query "Explain the conclusion." --no-reranker
```

回答內容包含實際檢索到的來源檔名與 PDF 頁碼。TXT / Markdown / DOCX 不會虛構頁碼。若找不到足夠證據，系統會直接回覆證據不足，不會呼叫 Answer Generation。

## 8. Evaluation

複製範例筆記到文件目錄並建立索引：

```powershell
Copy-Item .\data\examples\rag_retrieval_notes.md .\data\documents\
uv run rag-ingest .\data\documents
Copy-Item .\data\evaluation\evaluation_dataset.example.json .\data\evaluation\evaluation_dataset.json
```

執行：

```powershell
uv run rag-evaluate --dataset .\data\evaluation\evaluation_dataset.json --k 5
```

輸出 `reports/evaluation/`：

- JSON：每題 retrieval before/after reranking、sources、answer、judge detail。
- CSV：可用 Excel 檢視每題結果。
- Markdown：Aggregate Evaluation Report。

Dataset 必須為每一題提供 `relevant_chunk_ids` 或 `relevant_sources` 標籤。範例使用 `relevant_sources`，適合先跑 smoke evaluation；正式比較建議人工標記 relevant chunk IDs 和 graded relevance，並固定同一份資料集。

指標：Recall@K、Precision@K、MRR、nDCG@K、Context Relevance Precision，以及可選的 LLM-as-Judge Answer Faithfulness。Faithfulness 會額外呼叫 OpenRouter；若 Judge 失敗，結果為 `N/A`，不會用假數字補值。Evaluation 指標只對標註資料有效，不能單憑 Similarity Score 宣稱系統提升。

## 9. 測試與品質檢查

```powershell
uv run pytest
uv run pytest --cov=rag_app --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
```

要確認真實服務，另執行 `uv run rag-smoke` 及 `uv run rag-smoke --llm`。Unit Tests 不會消耗 OpenRouter 用量，也不會要求 LM Studio Server 在線。

## 10. 常見維護操作

### 更換 Embedding Model

不要直接沿用舊 Chroma Collection。先備份後刪除舊索引目錄及 manifest / contract，再重新 ingest：

```powershell
# 關閉使用 Chroma 的程式後執行；請先備份 storage 資料
Remove-Item -Recurse -Force .\storage\chroma
Remove-Item -Force .\storage\ingestion_manifest.json, .\storage\embedding_contract.json
uv run rag-ingest .\data\documents
```

### 調整 Chunk / Retrieval / Reranking

在 `.env` 調整 `CHUNK_SIZE`、`CHUNK_OVERLAP`、`DENSE_TOP_K`、`BM25_TOP_K`、`HYBRID_CANDIDATE_K`、`FINAL_TOP_K`、RRF 權重與 reranker 設定。調整 Chunking 後需重新建立索引；調整 retrieval / reranking 參數不需要重新生成 embeddings。

## 11. 專案目錄

```text
langchain_langgraph_rag/
├── pyproject.toml
├── .python-version
├── .env.example
├── README.md
├── data/
│   ├── documents/
│   ├── examples/
│   └── evaluation/
├── docs/
├── storage/
├── src/rag_app/
│   ├── application.py
│   ├── config/
│   ├── ingestion/
│   ├── embeddings/
│   ├── vectorstore/
│   ├── retrieval/
│   ├── graph/
│   ├── llm/
│   ├── prompts/
│   ├── evaluation/
│   └── utils/
├── scripts/
└── tests/
```

## 12. 官方文件

- [LangChain 文檔索引](https://docs.langchain.com/llms.txt)
- [LangChain Document Loaders](https://docs.langchain.com/oss/python/integrations/document_loaders)
- [LangChain Text Splitters](https://docs.langchain.com/oss/python/integrations/splitters)
- [LangChain Embeddings](https://docs.langchain.com/oss/python/integrations/embeddings)
- [OpenAIEmbeddings Integration](https://docs.langchain.com/oss/python/integrations/embeddings/openai)
- [LangGraph StateGraph / Graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)
- [Chroma LangChain Integration](https://docs.trychroma.com/integrations/frameworks/langchain)
- [LM Studio Embeddings API](https://lmstudio.ai/docs/developer/openai-compat/embeddings)
- [OpenRouter API](https://openrouter.ai/docs/api-reference/overview)
- [Sentence Transformers CrossEncoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- [BGE Reranker v2 M3](https://huggingface.co/BAAI/bge-reranker-v2-m3)

## 13. 驗證狀態與已知限制

此交付包含完整第一版 Source Code、測試、範例 Dataset、CLI 與文件。執行環境目前無法連線 PyPI（DNS/network unavailable），因此本次無法完成 `uv sync`、無法在容器中實際安裝 LangChain / LangGraph / Chroma，也無法建立真實 `uv.lock`。本機可執行的設定/常數測試已通過 21 項；完整 `pytest` 在收集階段因缺少 `langchain_core` 而停止（9 個測試模組未能收集），不是整套測試通過。這代表 LangChain Integration 的執行期相容性仍需在可連網的 Python 3.11 Windows 環境中完成首次 `uv sync` 與 tests；不可將靜態編譯或設定測試視為端到端 API 測試。

另有下列真實服務測試必須在你本機執行：LM Studio Qwen Embedding、Chroma Persistent Restart、OpenRouter Structured Output、Cross-Encoder 模型下載與 CPU latency。此專案不會假稱這些服務已在無法連線的容器中成功測試。
