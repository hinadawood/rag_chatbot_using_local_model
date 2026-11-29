"""Calls to LM Studio (OpenAI-compatible API): chat and embeddings."""
from functools import lru_cache

import openai
from openai import OpenAI

from .config import Settings

# nomic-embed expects a task prefix on every input
_PREFIX = {"document": "search_document: ", "query": "search_query: "}


class LLMError(RuntimeError):
    """Raised when LM Studio cannot be reached or returns an error."""

# LM Studio client wrapper (cached)

@lru_cache(maxsize=1)
def _client(base_url: str, api_key: str) -> OpenAI:
    # max_retries=0: fail fast if LM Studio is not running
    return OpenAI(base_url=base_url, api_key=api_key, max_retries=0)


def embed_texts(settings: Settings, texts: list[str], kind: str) -> list[list[float]]:
    """Embed texts with the LM Studio embedding model. kind: 'document' or 'query'."""
    client = _client(settings.llm_base_url, settings.llm_api_key)
    vectors: list[list[float]] = []
    try:
        for i in range(0, len(texts), settings.embed_batch_size):
            batch = [_PREFIX[kind] + t for t in texts[i : i + settings.embed_batch_size]]
            resp = client.embeddings.create(model=settings.embedding_model, input=batch)
            # keep the input order explicitly
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
    except openai.OpenAIError as exc:
        raise LLMError(f"Embedding call failed ({exc.__class__.__name__}): {exc}") from exc
    return vectors


def chat(settings: Settings, messages: list[dict]) -> str:
    """One chat completion. temperature 0 for stable, repeatable replies."""
    client = _client(settings.llm_base_url, settings.llm_api_key)
    try:
        resp = client.chat.completions.create(
            model=settings.llm_model, messages=messages, temperature=0
        )
    except openai.OpenAIError as exc:
        raise LLMError(f"Chat call failed ({exc.__class__.__name__}): {exc}") from exc
    return (resp.choices[0].message.content or "").strip()
