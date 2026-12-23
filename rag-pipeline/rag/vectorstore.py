"""Step 4 - Persist embeddings in ChromaDB (local, open source)."""
from __future__ import annotations

from dataclasses import dataclass

import chromadb


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    score: float = 0.0


class ChromaStore:
    def __init__(self, persist_dir: str, collection: str):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.col.count()

    def delete_source(self, source: str) -> None:
        """Remove every chunk of a file, so a re-ingest of an edited file leaves no stale chunks."""
        self.col.delete(where={"source": source})

    def upsert(self, ids, embeddings, documents, metadatas, batch_size: int = 1000) -> None:
        for i in range(0, len(ids), batch_size):
            s = slice(i, i + batch_size)
            self.col.upsert(ids=ids[s], embeddings=embeddings[s], documents=documents[s], metadatas=metadatas[s])

    def query(self, embedding: list[float], k: int) -> list[Hit]:
        n = min(k, self.count())
        if n == 0:
            return []
        res = self.col.query(
            query_embeddings=[embedding], n_results=n, include=["documents", "metadatas", "distances"]
        )
        return [
            Hit(i, d, m, 1.0 - dist)  # cosine distance -> similarity
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def get_all(self) -> list[Hit]:
        res = self.col.get(include=["documents", "metadatas"])
        return [Hit(i, d, m) for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
