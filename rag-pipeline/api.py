"""REST API + web UI.  Run:  uvicorn api:app --host 0.0.0.0 --port 8000   then open http://localhost:8000"""
import logging
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from config import settings
from rag.loaders import SUPPORTED
from rag.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Open-source RAG API", version="1.1")
rag = RAGPipeline()
UI = Path(__file__).resolve().parent / "static" / "index.html"


class QueryRequest(BaseModel):
    question: str
    source: str | None = None          # optional: restrict to one file (name or path)
    history: list[dict] | None = None  # optional chat history [{"role": "user"|"assistant", "content": ...}]
    debug: bool = False                # include the exact LLM prompt and the per-stage retrieval trace


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(UI)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": rag.store.count(), "llm": settings.llm_model,
            "embedder": settings.embed_model, "reranker": settings.rerank_model or None,
            "top_k_final": settings.top_k_final}


@app.get("/documents")
def documents():
    return rag.documents()


@app.delete("/documents")
def delete_document(source: str):
    rag.delete_document(source)
    return {"deleted": source, "chunks": rag.store.count()}


@app.post("/ingest")
def ingest(files: list[UploadFile] = File(...)):
    results, errors = [], []
    for file in files:
        name = Path(file.filename or "").name
        if Path(name).suffix.lower() not in SUPPORTED:
            errors.append({"file": name, "error": f"Unsupported type. Allowed: {sorted(SUPPORTED)}"})
            continue
        dest = Path(settings.data_dir) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        n = rag.ingest(str(dest))
        (results if n else errors).append(
            {"file": name, "chunks_indexed": n} if n else {"file": name, "error": "No text could be extracted"})
    if errors and not results:
        raise HTTPException(400, {"errors": errors})
    return {"indexed": results, "errors": errors, "total_chunks": rag.store.count()}


@app.post("/query")
def query(req: QueryRequest):
    where = {"source": req.source} if req.source else None
    try:
        return rag.query(req.question, where, req.history).to_dict(debug=req.debug)
    except Exception as e:  # e.g. Ollama not running
        raise HTTPException(502, f"{type(e).__name__}: {e}")


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    where = {"source": req.source} if req.source else None
    _, tokens = rag.stream(req.question, where)
    return StreamingResponse(tokens, media_type="text/plain")
