"""Step 2 - Split documents into overlapping chunks (recursive character splitter)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .loaders import Document

SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    """Split on the coarsest separator first, falling back to finer ones for oversized pieces."""
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    out: list[str] = []
    for part in text.split(sep):
        if len(part) > size:
            out.extend(_split(part, size, rest))
        elif part:
            out.append(part + (sep.strip() if sep == ". " else ""))
    return out


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    pieces = _split(_clean(text), chunk_size, SEPARATORS)
    chunks: list[str] = []
    cur = ""
    for p in (p.strip() for p in pieces):
        if not p:
            continue
        if cur and len(cur) + 1 + len(p) > chunk_size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:  # start overlap on a word boundary
                tail = tail[tail.index(" ") + 1 :]
            cur = f"{tail} {p}".strip()
        else:
            cur = f"{cur} {p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def chunk_documents(docs: list[Document], chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        for i, piece in enumerate(split_text(doc.text, chunk_size, overlap)):
            meta = {**doc.metadata, "chunk_index": i}
            # Deterministic id => re-ingesting the same file upserts instead of duplicating
            raw = f"{meta.get('source')}|{meta.get('page')}|{i}|{piece}"
            out.append(Chunk(hashlib.sha1(raw.encode()).hexdigest(), piece, meta))
    return out
