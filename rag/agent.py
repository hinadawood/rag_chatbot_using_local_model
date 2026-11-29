"""Agent loop: rewrite -> retrieve -> rerank -> answer -> (NOT_FOUND? new query, retry)."""
import re
from dataclasses import dataclass, field

from . import prompts
from .config import Settings
from .llm import chat
from .retrieval import Retrieved, fetch_top_k, rerank

NOT_IN_DOCS_REPLY = "I could not find this in the documents."


@dataclass
class Attempt:
    query: str
    chunks: list[Retrieved]
    messages: list[dict]  # exact messages sent to the LLM for the answer
    reply: str


@dataclass
class TurnResult:
    answer: str
    found: bool
    attempts: list[Attempt] = field(default_factory=list)


def _clean_query(raw: str, fallback: str) -> str:
    """Keep the first line, drop quotes. Fall back to the user's question if empty."""
    lines = raw.strip().splitlines()
    query = lines[0].strip().strip("\"'`") if lines else ""
    return query or fallback


_SENTINEL = re.compile(r"NOT[_\s]?FOUND", re.IGNORECASE)


def strip_sentinel(reply: str) -> str:
    """Remove the NOT_FOUND marker (any case, also 'NOT FOUND'). Small models sometimes append it
    to a real answer. Returns "" when nothing but the marker was there."""
    if not _SENTINEL.search(reply):
        return reply.strip()
    return _SENTINEL.sub("", reply).strip(" \n\t.:;,-*\"'")


def run_turn(settings: Settings, question: str, history: list[dict]) -> TurnResult:
    """Answer one question. At most 1 + max_retries searches."""
    result = TurnResult(answer=NOT_IN_DOCS_REPLY, found=False)
    failed: list[str] = []

    for attempt_no in range(settings.max_retries + 1):
        # first pass: standalone query; retries: a different query
        if attempt_no == 0 and not history:
            raw = question  # nothing to resolve, a rewrite would only add noise
        elif attempt_no == 0:
            raw = chat(settings, prompts.rewrite_messages(question, history))
        else:
            raw = chat(settings, prompts.retry_messages(question, history, failed))
        query = _clean_query(raw, question)

        chunks = rerank(settings, query, fetch_top_k(settings, query))
        messages = prompts.answer_messages(question, history, chunks)
        reply = chat(settings, messages)
        result.attempts.append(Attempt(query, chunks, messages, reply))

        answer = strip_sentinel(reply)
        if answer:  # empty after removing the sentinel means NOT_FOUND
            result.answer, result.found = answer, True
            return result
        failed.append(query)

    return result
