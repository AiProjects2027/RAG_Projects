"""Step 1 - Load raw documents (PDF, DOCX, HTML, TXT, MD) into plain text + metadata."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".html", ".htm", ".txt", ".md"}


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


def _load_pdf(path: Path) -> Iterator[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            yield Document(text, {"source": str(path), "page": i})


def _load_docx(path: Path) -> Iterator[Document]:
    import docx  # python-docx

    d = docx.Document(str(path))
    text = "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
    # Tables are common in enterprise docs - flatten them row by row
    for table in d.tables:
        for row in table.rows:
            text += "\n" + " | ".join(c.text.strip() for c in row.cells)
    yield Document(text, {"source": str(path), "page": 0})


def _load_html(path: Path) -> Iterator[Document]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    yield Document(soup.get_text("\n"), {"source": str(path), "page": 0})


def _load_text(path: Path) -> Iterator[Document]:
    yield Document(path.read_text(encoding="utf-8", errors="ignore"), {"source": str(path), "page": 0})


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".html": _load_html,
    ".htm": _load_html,
    ".txt": _load_text,
    ".md": _load_text,
}


def load_path(path: str | Path) -> list[Document]:
    """Load a single file or every supported file under a directory (recursive)."""
    # Resolve to one canonical absolute path, so "data/docs/x.pdf", "./data/docs/x.pdf" and "C:\...\x.pdf"
    # are the same source - otherwise re-ingesting via a different spelling would duplicate chunks.
    path = Path(path).resolve()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
    docs: list[Document] = []
    for f in files:
        loader = _LOADERS.get(f.suffix.lower())
        if not loader:
            log.warning("Skipping unsupported file: %s", f)
            continue
        try:
            docs.extend(loader(f))
        except Exception as e:  # one bad file should not kill the whole ingest
            log.error("Failed to load %s: %s", f, e)
    log.info("Loaded %d document sections from %d files", len(docs), len(files))
    return docs
