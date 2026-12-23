# Open-source RAG pipeline (end to end)

```
Docs (PDF/DOCX/HTML/MD/TXT)
   │  rag/loaders.py      pypdf, python-docx, BeautifulSoup
   ▼
Chunks (recursive split, overlap, deterministic ids)
   │  rag/chunking.py
   ▼
Embeddings  BAAI/bge-small-en-v1.5   (sentence-transformers)
   │  rag/embeddings.py
   ▼
Vector store  ChromaDB (persistent, cosine)
   │  rag/vectorstore.py
   ▼
Query ─► Vector search ─┐
      └► BM25 keyword ──┴► RRF fusion ─► Cross-encoder rerank (bge-reranker-base)
                                          rag/retriever.py
   ▼
Prompt with numbered context + citation rules
   ▼
LLM  Llama 3.1 8B via Ollama (local)        rag/llm.py
   ▼
Answer + sources   ◄── CLI (cli.py) / REST API (api.py) / Eval (evaluate.py)
```

## Quick start (local)

```bash
# 1. LLM server
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1:8b          # or qwen2.5:7b, mistral, phi3 ...

# 2. Python deps (3.10+)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Index documents (put your files in data/docs)
python cli.py ingest data/docs

# 4. Ask
python cli.py ask "Who approves expenses above 50,000 INR?"
python cli.py chat                     # interactive, streaming

# 5. Web UI + API
uvicorn api:app --port 8000
#    open http://localhost:8000  -> upload files, ask, inspect answer / sources / prompt / retrieval trace
curl -F "files=@mydoc.pdf" -F "files=@notes.md" localhost:8000/ingest
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"question": "What is the refund window?", "debug": true}'
```

## Web UI (RAG Studio)

`static/index.html`, served by the API at `/`. No build step and no external libraries.

- **Documents**: drag-and-drop upload (several files at once), indexed files with chunk/page counts,
  remove a file from the index, click a file to search only that file.
- **Answer**: citations like [1] are clickable and jump to their source; per-stage timings
  (vector search, BM25, fusion, rerank, LLM).
- **Sources**: the chunks sent to the LLM with their rerank scores.
- **Prompt sent to LLM**: the exact system and user messages, with character and approximate token counts.
- **Retrieval trace**: rankings after vector search, BM25, RRF fusion and reranking side by side.
  Hover a chunk to see where it ranked at each stage; green rows were sent to the LLM.
- **Raw JSON**: the full `/query` response.

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/health` | Status, chunk count, model names |
| GET | `/documents` | Indexed files with chunk and page counts |
| DELETE | `/documents?source=...` | Remove a file from the index (the file on disk is kept) |
| POST | `/ingest` | Upload and index one or more files (`files` form field) |
| POST | `/query` | Answer + sources; `"debug": true` adds `prompt` and `trace` |
| POST | `/query/stream` | Streamed answer text |

## Docker

```bash
docker compose up -d --build
docker compose exec ollama ollama pull llama3.1:8b
```

## Evaluate

```bash
python evaluate.py eval/questions.jsonl --no-llm   # retrieval only: hit@k, MRR
python evaluate.py eval/questions.jsonl            # + keyword recall in answers
```

## Configuration (env vars, see config.py)

| Variable | Default | Notes |
|---|---|---|
| RAG_EMBED_MODEL | BAAI/bge-small-en-v1.5 | `BAAI/bge-m3` for multilingual |
| RAG_RERANK_MODEL | BAAI/bge-reranker-base | empty string disables rerank |
| RAG_LLM_MODEL | llama3.1:8b | any Ollama model |
| RAG_CHUNK_SIZE / RAG_CHUNK_OVERLAP | 800 / 120 | characters |
| RAG_TOP_K_RETRIEVE / RAG_TOP_K_FINAL | 20 / 5 | candidates / chunks to LLM |

## Scaling up (swap-in points)

- **Vector DB**: replace `ChromaStore` with Qdrant, Milvus, or pgvector (same 5 methods).
  Qdrant/OpenSearch also do hybrid search server-side, which replaces the in-memory BM25.
- **LLM serving**: vLLM exposes an OpenAI-compatible API; write a 20-line `VLLMLLM` with the same `chat`/`stream` methods.
- **Parsing**: for scanned PDFs or complex tables use `unstructured`, `docling`, or `marker`.
- **Batch ingestion**: on Spark/Databricks, run `chunk_documents` + `embed_documents` in a `mapPartitions`
  UDF and write to the vector DB in bulk.
- **Evaluation**: add RAGAS (faithfulness, answer relevancy, context precision) for LLM-judged metrics.
