"""Block 1: settings. Secrets and endpoints come from .env, tuning values live here."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent


def _require(name: str) -> str:
    """Read a required env var, fail early with a clear message."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing env var {name}. Add it to .env (see .env.example).")
    return value


@dataclass(frozen=True)
class Settings:
    # --- from .env ---
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    embedding_model: str
    # --- input data: swap PDFs here, no logic changes needed ---
    pdf_paths: tuple[Path, ...] = (
        BASE_DIR / "Local_LLM_RAG_Chatbot_Plan_KB_1.pdf",
        BASE_DIR / "Local_LLM_RAG_Chatbot_Plan_KB_2.pdf",
    )
    # --- vector store ---
    chroma_path: Path = BASE_DIR / "chroma_db"
    collection_name: str = "knowledge_base"
    # --- chunking (tokens, counted with tiktoken) ---
    chunk_tokens: int = 400
    chunk_overlap: int = 50
    embed_batch_size: int = 32
    # --- retrieval ---
    top_k: int = 5
    rerank_keep: int = 3
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # --- agent loop ---
    max_retries: int = 2
    history_turns: int = 3


def load_settings() -> Settings:
    """Load .env (if present) and build the Settings object."""
    load_dotenv(BASE_DIR / ".env")
    return Settings(
        llm_base_url=_require("LOCAL_LLM_BASE_URL"),
        llm_model=_require("LOCAL_LLM_MODEL"),
        llm_api_key=_require("LOCAL_LLM_API_KEY"),
        embedding_model=_require("EMBEDDING_DEPLOYMENT_NAME"),
    )
