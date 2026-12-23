"""Ties every step together: ingest -> chunk -> embed -> store -> retrieve -> rerank -> generate."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from config import Settings, settings as default_settings

from .chunking import chunk_documents
from .embeddings import Embedder
from .llm import OllamaLLM
from .loaders import load_path
from .retriever import HybridRetriever
from .vectorstore import ChromaStore, Hit

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise assistant that answers questions using ONLY the provided context.
Rules:
- Cite the sources you used with their bracket numbers, e.g. [1] or [2][3].
- If the context does not contain the answer, say "I don't know based on the provided documents."
- Do not invent facts, numbers or names that are not in the context.
- Be concise."""


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Hit]
    prompt: list[dict] = field(default_factory=list)   # exact messages sent to the LLM
    trace: dict = field(default_factory=dict)          # per-stage rankings + timings

    def to_dict(self, debug: bool = False) -> dict:
        out = {
            "question": self.question,
            "answer": self.answer,
            "sources": [
                {"ref": i, "source": h.metadata.get("source"), "page": h.metadata.get("page"),
                 "score": round(h.score, 4), "text": h.text}
                for i, h in enumerate(self.sources, start=1)
            ],
        }
        if debug:
            out["prompt"] = self.prompt
            out["trace"] = self.trace
        return out


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        src = Path(str(h.metadata.get("source", "unknown"))).name  # file name only: fewer tokens, no server paths
        page = h.metadata.get("page")
        label = f"{src}, page {page}" if page else src
        blocks.append(f"[{i}] ({label})\n{h.text}")
    return "\n\n---\n\n".join(blocks)


class RAGPipeline:
    def __init__(self, cfg: Settings = default_settings):
        self.cfg = cfg
        self.embedder = Embedder(cfg.embed_model)
        self.store = ChromaStore(cfg.chroma_dir, cfg.collection)
        self.retriever = HybridRetriever(self.store, self.embedder, cfg.rerank_model)
        self.llm = OllamaLLM(cfg.llm_model, cfg.ollama_url, cfg.llm_temperature)

    # ---------- Indexing ----------
    def ingest(self, path: str) -> int:
        docs = load_path(path)
        chunks = chunk_documents(docs, self.cfg.chunk_size, self.cfg.chunk_overlap)
        if not chunks:
            log.warning("No chunks produced from %s", path)
            return 0
        for source in {c.metadata["source"] for c in chunks}:
            self.store.delete_source(source)
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.upsert(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        self.retriever.refresh()
        log.info("Indexed %d chunks (collection now holds %d)", len(chunks), self.store.count())
        return len(chunks)

    # ---------- Querying ----------
    def retrieve(self, question: str, where: dict | None = None) -> list[Hit]:
        return self.retriever.retrieve(question, self.cfg.top_k_retrieve, self.cfg.top_k_final, where)

    def _messages(self, question: str, hits: list[Hit], history: list[dict] | None = None) -> list[dict]:
        user = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"
        return [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []), {"role": "user", "content": user}]

    def documents(self) -> list[dict]:
        """Every indexed file with its chunk and page counts."""
        docs: dict[str, dict] = {}
        for h in self.store.get_all():
            src = str(h.metadata.get("source"))
            d = docs.setdefault(src, {"source": src, "name": Path(src).name, "chunks": 0, "pages": set()})
            d["chunks"] += 1
            d["pages"].add(h.metadata.get("page"))
        return sorted(({**d, "pages": len(d["pages"])} for d in docs.values()), key=lambda d: d["name"].lower())

    def delete_document(self, source: str) -> None:
        self.store.delete_source(source)
        self.retriever.refresh()

    def query(self, question: str, where: dict | None = None, history: list[dict] | None = None) -> Answer:
        if self.store.count() == 0:
            return Answer(question, f"The index is empty ({self.cfg.chroma_dir}). "
                                    "Run `python cli.py ingest <folder>` first.", [])
        trace: dict = {}
        hits = self.retriever.retrieve(question, self.cfg.top_k_retrieve, self.cfg.top_k_final, where, trace)
        if not hits:
            return Answer(question, "No matching chunks were retrieved for this question.", [], [], trace)
        messages = self._messages(question, hits, history)
        t0 = time.perf_counter()
        text = self.llm.chat(messages)
        trace.setdefault("timings_ms", {})["llm"] = round((time.perf_counter() - t0) * 1000, 1)
        trace["models"] = {"embedder": self.cfg.embed_model, "reranker": self.cfg.rerank_model or None,
                           "llm": self.cfg.llm_model}
        return Answer(question, text, hits, messages, trace)

    def stream(self, question: str, where: dict | None = None) -> tuple[list[Hit], Iterator[str]]:
        hits = self.retrieve(question, where)
        return hits, self.llm.stream(self._messages(question, hits))
