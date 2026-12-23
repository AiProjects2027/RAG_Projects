"""Central configuration. Every value can be overridden with an environment variable."""
import os
from dataclasses import dataclass
from pathlib import Path

# Anchor default paths to the project folder, so commands work from any working directory
BASE_DIR = Path(__file__).resolve().parent


def _env(name: str, default):
    val = os.getenv(name)
    if val is None:
        return default
    return type(default)(val)


@dataclass(frozen=True)
class Settings:
    # Paths
    data_dir: str = _env("RAG_DATA_DIR", str(BASE_DIR / "data" / "docs"))
    chroma_dir: str = _env("RAG_CHROMA_DIR", str(BASE_DIR / "storage" / "chroma"))
    collection: str = _env("RAG_COLLECTION", "docs")

    # Models (all open source, pulled from Hugging Face / Ollama)
    embed_model: str = _env("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    rerank_model: str = _env("RAG_RERANK_MODEL", "BAAI/bge-reranker-base")  # "" disables reranking
    llm_model: str = _env("RAG_LLM_MODEL", "llama3.1:8b")
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    llm_temperature: float = _env("RAG_LLM_TEMPERATURE", 0.1)

    # Chunking (characters)
    chunk_size: int = _env("RAG_CHUNK_SIZE", 800)
    chunk_overlap: int = _env("RAG_CHUNK_OVERLAP", 120)

    # Retrieval
    top_k_retrieve: int = _env("RAG_TOP_K_RETRIEVE", 20)  # candidates from each retriever
    top_k_final: int = _env("RAG_TOP_K_FINAL", 5)         # chunks sent to the LLM


settings = Settings()
