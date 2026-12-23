"""Step 5 - Hybrid retrieval: BM25 (keyword) + vector search, fused with RRF, then cross-encoder rerank."""
from __future__ import annotations

import re
import time
from pathlib import Path

from rank_bm25 import BM25Okapi

from .embeddings import Embedder
from .vectorstore import ChromaStore, Hit

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _matches(stored, wanted, key: str) -> bool:
    """Exact match, except "source" also accepts a bare file name or any spelling of the same path."""
    if stored == wanted:
        return True
    if key == "source" and stored is not None:
        s, w = Path(str(stored)), Path(str(wanted))
        if w.name == str(wanted):  # a bare file name was given
            return s.name == w.name
        return s.resolve() == w.resolve()
    return False


def rrf_scores(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge ranked id lists. Robust because it uses ranks, not incomparable raw scores."""
    scores = rrf_scores(rankings, k)
    return sorted(scores, key=scores.get, reverse=True)


class HybridRetriever:
    def __init__(self, store: ChromaStore, embedder: Embedder, rerank_model: str = ""):
        self.store = store
        self.embedder = embedder
        self.reranker = None
        if rerank_model:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(rerank_model)
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the in-memory BM25 index from the vector store (call after ingest)."""
        self._corpus = self.store.get_all()
        self._bm25 = BM25Okapi([tokenize(h.text) for h in self._corpus]) if self._corpus else None

    def _bm25_search(self, query: str, k: int) -> list[Hit]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(self._corpus[i].id, self._corpus[i].text, self._corpus[i].metadata, float(scores[i]))
                for i in top if scores[i] > 0]

    def retrieve(self, query: str, k_retrieve: int = 20, k_final: int = 5, where: dict | None = None,
                 trace: dict | None = None) -> list[Hit]:
        """Hybrid retrieval. Pass a dict as `trace` to get every stage's ranking and timing back in it."""
        t0 = time.perf_counter()
        vector_hits = self.store.query(self.embedder.embed_query(query), k_retrieve)
        t1 = time.perf_counter()
        keyword_hits = self._bm25_search(query, k_retrieve)
        t2 = time.perf_counter()

        pool = {h.id: Hit(h.id, h.text, h.metadata, h.score) for h in keyword_hits + vector_hits}
        fused = rrf_scores([[h.id for h in vector_hits], [h.id for h in keyword_hits]])
        fused_ids = sorted(fused, key=fused.get, reverse=True)
        candidates = [pool[i] for i in fused_ids[:k_retrieve]]
        for h in candidates:
            h.score = fused[h.id]

        if where:  # metadata filter, e.g. {"source": "policy.pdf"} or a full path
            candidates = [h for h in candidates if all(_matches(h.metadata.get(k), v, k) for k, v in where.items())]
        fused_view = _view(candidates, "rrf")
        t3 = time.perf_counter()

        if self.reranker and candidates:
            scores = self.reranker.predict([(query, h.text) for h in candidates])
            for h, s in zip(candidates, scores):
                h.score = float(s)
            candidates.sort(key=lambda h: h.score, reverse=True)
        t4 = time.perf_counter()

        if trace is not None:
            trace.update({
                "vector": _view(vector_hits, "cosine"),
                "bm25": _view(keyword_hits, "bm25"),
                "fused": fused_view,
                "reranked": _view(candidates, "rerank" if self.reranker else "rrf"),
                "kept": k_final,
                "timings_ms": {"vector_search": _ms(t0, t1), "bm25_search": _ms(t1, t2),
                               "fusion": _ms(t2, t3), "rerank": _ms(t3, t4)},
            })
        return candidates[:k_final]


def _ms(a: float, b: float) -> float:
    return round((b - a) * 1000, 1)


def _view(hits: list[Hit], kind: str) -> list[dict]:
    """A light, JSON-friendly snapshot of a ranking (scores are copied, so later stages can't change them)."""
    return [{"id": h.id, "source": Path(str(h.metadata.get("source", ""))).name, "page": h.metadata.get("page"),
             "chunk": h.metadata.get("chunk_index"), "score": round(float(h.score), 4), "kind": kind}
            for h in hits]
