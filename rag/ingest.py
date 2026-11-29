"""Ingest: PDF -> pages -> token chunks -> embeddings -> ChromaDB."""
from dataclasses import dataclass
from pathlib import Path

import tiktoken
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .config import Settings
from .llm import embed_texts
from .store import reset_collection

# tiktoken is only a token counter here; counts are approximate for nomic
_ENCODING = tiktoken.get_encoding("cl100k_base")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    page: int


def read_pdf(path: Path) -> list[tuple[int, str]]:
    """Return (page_number, text) for each page that has text. Pages are 1-based."""
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    try:
        reader = PdfReader(path)
        pages = [(i, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages, 1)]
    except PyPdfError as exc:
        raise RuntimeError(f"Cannot read {path.name}: {exc}") from exc
    return [(n, t) for n, t in pages if t]  # skip empty pages


def chunk_text(text: str, source: str, page: int, size: int, overlap: int) -> list[Chunk]:
    """Cut one page into windows of `size` tokens; each starts `overlap` tokens before the last ended."""
    ids = _ENCODING.encode(text)
    step = size - overlap
    chunks: list[Chunk] = []
    for n, start in enumerate(range(0, len(ids), step)):
        window = ids[start : start + size]
        chunks.append(Chunk(f"{source}:p{page}:c{n}", _ENCODING.decode(window), source, page))
        if start + size >= len(ids):  # window reached the end, no tail-only chunk
            break
    return chunks

# Ingest all PDFs specified in the settings into the vector store.
# PDF, chunk, embed, store

def ingest_all(settings: Settings) -> int:
    """Rebuild the vector store from all configured PDFs. Returns the number of chunks stored."""
    chunks: list[Chunk] = []
    for path in settings.pdf_paths:
        for page, text in read_pdf(path):
            chunks += chunk_text(text, path.name, page, settings.chunk_tokens, settings.chunk_overlap)
    if not chunks:
        raise RuntimeError("No text found in the PDFs.")

    # embed first: if LM Studio is down we fail before wiping the old index
    vectors = embed_texts(settings, [c.text for c in chunks], kind="document")
    collection = reset_collection(settings)
    collection.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=vectors,
        metadatas=[{"source": c.source, "page": c.page} for c in chunks],
    )
    return len(chunks)
