# LangChain + LangGraph RAG（Windows / Python 3.11）

這是一套模組化的本機文件 RAG 專案。**Embedding 固定使用本機 LM Studio 的 Qwen3 Embedding 8B；LLM 只透過 OpenRouter 進行回答生成。** 不使用 Ollama，也不使用雲端 Embedding Provider。

> 本專案明確鎖定 Python 3.11（`.python-version` 與 `requires-python` 一致）。Python 3.12/3.13 不在此專案的支援範圍內，以避免跨版本依賴差異。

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
                               OpenRouter ChatOpenRouter (cloud LLM)
                                               │
                                               ▼
                          Evidence-bound claims + source/page citations
```

### 架構決策

- **文件 Loader**：LangChain 官方文件目前將舊 `langchain-community` PDF loaders 標示為 unmaintained。此專案直接使用 PyMuPDF，並將結果轉成標準 LangChain `Document`；DOCX 使用 `python-docx`。這是為了保留頁碼與 heading metadata 的小型 Loader 層，不是重寫文件框架。
- **Chunking**：使用 `langchain-text-splitters` 的 `RecursiveCharacterTextSplitter`；額外的 Section Parser 只負責辨識 Academic Paper 常見標題。`chunk_size` / `chunk_overlap` 是字元數，不是 Token 數。
- **Embedding**：使用 LangChain `OpenAIEmbeddings` 作為 OpenAI-compatible transport，再包一層 `Embeddings` Adapter，僅加入 Qwen3 Query Instruction、批次控制和維度驗證。Document Embedding 不加 query instruction。
- **OpenRouter LLM**：使用 LangChain 官方 `langchain-openrouter` / `ChatOpenRouter` integration；Timeout 設定以秒提供並轉換成 integration 要求的毫秒，並使用內建 retries 與 app attribution。
- **Chroma**：使用 `langchain-chroma` 的 `Chroma` VectorStore，持久化目錄在本機 `storage/chroma/`。另以 JSON manifest 記錄文件與 chunk IDs，方便 incremental update/delete。
- **BM25**：底層使用成熟的 `rank-bm25` `BM25Okapi`；只寫一個 `BaseRetriever` Adapter 讓它接入 LangChain。中文初始 Tokenizer 使用 CJK character bigrams，之後可依評估結果替換成領域 tokenizer。
- **RRF**：直接使用 `langchain-classic` 的 `EnsembleRetriever`，不自行實作 RRF。
- **Reranking**：Sentence Transformers `CrossEncoder` 透過 LangChain Core `BaseCrossEncoder` 介面呼叫，並由 LangChain `CrossEncoderReranker` 負責一般排序流程，預設 CPU。模型首次載入需要從 Hugging Face 下載，之後使用本機 cache。沒有假設 Intel Arc 可加速 PyTorch。
- **Parent-Child**：第一版不預設開啟 Parent-Child Store。應先以 Chunk-level Hybrid + Reranker 建立基線，再由 Evaluation Dataset 證明擴展 Parent Context 能改善 Recall / Context Relevance 後再加入，避免沒有證據的複雜化。
- **Evidence Gate**：空索引不會觸發 Query Rewrite，也不會產生答案。候選經 reranking 後先檢查最少證據數及可選的 `RERANKER_MIN_SCORE`，再由 OpenRouter Structured Output 對實際 Context 作保守的語意可回答性判斷。不足時會有限次 Query Rewrite；驗證模型呼叫失敗則 fail-closed。此模型判斷仍可能誤判，並非形式化 entailment 證明。`RERANKER_MIN_SCORE` 預設不設值，因 Cross-Encoder 分數應先以標註 Dataset 校準。答案中的 citations 會與實際 Context 的 `chunk_id` 比對；未檢索到的 ID 會被丟棄。

## 2. 環境需求

- Windows 11 x64
- Python 3.11 x64
- PowerShell 7
- Visual Studio Code
- `uv`
- LM Studio 已安裝 `text-embedding-qwen3-embedding-8b`，本機 Server 開啟於 `http://localhost:1234/v1`
- OpenRouter API Key

## 3. 安裝

在 VS Code 開啟專案資料夾，PowerShell 進入專案根目錄。建議先檢查 Git 狀態與 `.env`，再執行安裝：

```powershell
uv python pin 3.11
uv sync --extra rerank --group dev
Copy-Item .env.example .env
```

`--extra rerank` 會安裝 Sentence Transformers 6.3+ 與 PyTorch。專案透過 uv 將 `torch` 明確固定到官方 CPU wheel index（`https://download.pytorch.org/whl/cpu`），並將 Cross-Encoder `device=cpu`；不安裝或假設 CUDA / Intel Arc 加速。uv 官方文件說明該 CPU index 提供 Windows / macOS CPU wheels。若只想先測試 ingestion / retrieval，不安裝 Cross-Encoder 相依套件，可暫時使用 `uv sync --group dev`，並在 `.env` 設定 `RERANKER_ENABLED=false`。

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

回答內容包含實際檢索到的來源檔名與 PDF 頁碼。TXT / Markdown / DOCX 不會虛構頁碼。若語意證據檢查確認資料不足，系統不會呼叫 Answer Generation，而會明確回覆證據不足。通常每次成功回答至少會呼叫一次 OpenRouter 做 Evidence Validation，再呼叫一次產生答案；Query Rewrite 或 Evaluation Faithfulness Judge 可能增加請求次數。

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

- JSON：每題 retrieval before/after reranking 的完整排序、source/page、answer、judge detail。
- CSV：可用 Excel 檢視排名與每題結果。
- Markdown：Aggregate Evaluation Report。

Dataset 必須為每一題提供非空陣列 `relevant_chunk_ids` 或 `relevant_sources` 標籤。範例使用 `relevant_sources`，適合先跑 smoke evaluation；正式比較建議人工標記 relevant chunk IDs，固定同一份資料集和索引快照。現行 nDCG 使用 binary relevance（相關 / 不相關），尚未接收 graded relevance。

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
│   ├── PROJECT_CONTEXT.md
│   ├── SOURCE_FILES.md
│   ├── architecture.md
│   ├── verification-report.md
│   └── git-workflow.md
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
- [OpenRouter Chat Model Integration (`ChatOpenRouter`)](https://docs.langchain.com/oss/python/integrations/chat/openrouter)
- [Chroma LangChain Integration](https://docs.trychroma.com/integrations/frameworks/langchain)
- [LM Studio Embeddings API](https://lmstudio.ai/docs/developer/openai-compat/embeddings)
- [OpenRouter API](https://openrouter.ai/docs/api-reference/overview)
- [Sentence Transformers CrossEncoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- [uv + PyTorch CPU index](https://docs.astral.sh/uv/guides/integration/pytorch/)
- [BGE Reranker v2 M3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- [Sentence Transformers CrossEncoder API](https://sbert.net/docs/package_reference/cross_encoder/model.html)

## 13. 驗證狀態與已知限制

此交付包含 Phase 1–8 的第一版 Source Code、CLI、Unit Tests、範例 Dataset、Architecture 文件和 Evaluation Runner。開發容器為 Linux / Python 3.13.5，且無法連線 PyPI（DNS/network unavailable）；你的正式目標是 Windows / Python 3.11。故本次無法完成 `uv sync`、無法下載安裝 LangChain / LangGraph / Chroma 等整套依賴，也無法由 uv 產生經過解析的 `uv.lock`。請在可連網的目標機器執行 `uv sync --extra rerank --group dev`，它會依 `pyproject.toml` 生成 `uv.lock`；再將 lockfile 加入版本控制。

在真實現有環境（Pydantic Settings / Pytest / PyMuPDF / python-docx）執行的基礎設定測試有獨立紀錄；另以臨時、未納入專案的 LangChain / LangGraph 相容性 stub 執行整套邏輯測試。stub 測試只能驗證本專案節點、狀態、資料處理和路由邏輯，不代表官方套件 API 或 Vector DB 真實整合測試通過。請以 `docs/verification-report.md` 的環境、命令和結果為準。

以下仍須在目標機器驗收：真實 LangChain / LangGraph / Chroma API compatibility、LM Studio Qwen Embedding、Chroma restart persistence、OpenRouter tool-based structured output、Cross-Encoder 模型下載和 CPU latency。首次執行 `uv run rag-smoke --reranker` 會下載 reranker checkpoint；首次執行 `uv run rag-smoke --llm` 會產生 OpenRouter API 用量。本交付不會把 stub 測試、靜態編譯或設定測試表述為真實 API 端到端測試。


## 14. 專案維護筆記

若要延續開發或切換工作環境，先閱讀 `docs/PROJECT_CONTEXT.md`；該文件記錄模組分工、核心不變量、Git 備份點與目前測試限制，避免重新推斷架構。
