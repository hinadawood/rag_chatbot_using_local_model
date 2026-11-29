"""Prompt templates and message builders."""
from .retrieval import Retrieved

NOT_FOUND = "NOT_FOUND"

REWRITE_SYSTEM = (
    "Rewrite the last question as one short standalone search query, "
    "replacing words like 'it', 'that', 'they' with what they refer to in the chat history. "
    "Keep the user's own keywords. Output the query on one line and nothing else.\n"
    "Example:\n"
    "History: user: What is llama.cpp? / assistant: An engine that runs model files.\n"
    "Question: Who made it?\n"
    "Query: Who made llama.cpp"
)

RETRY_SYSTEM = (
    "You write search queries for a document search. "
    "The queries below found no answer. Write ONE different short search query "
    "for the same question, using other keywords or synonyms. "
    "Output the query on one line and nothing else."
)

ANSWER_SYSTEM = (
    "You answer from a document. First find the sentences in the context that relate to the question. "
    f"If there are none, reply {NOT_FOUND}. "
    "Otherwise answer briefly using only those sentences. Never add facts that are not in the context."
)


def _history_text(history: list[dict]) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"{m['role']}: {m['content']}" for m in history)


def rewrite_messages(question: str, history: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": REWRITE_SYSTEM},
        {"role": "user", "content": f"Chat history:\n{_history_text(history)}\n\nQuestion: {question}"},
    ]


def retry_messages(question: str, history: list[dict], failed: list[str]) -> list[dict]:
    failed_text = "\n".join(f"- {q}" for q in failed)
    return [
        {"role": "system", "content": RETRY_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Chat history:\n{_history_text(history)}\n\nQuestion: {question}\n\n"
                f"Queries that failed:\n{failed_text}"
            ),
        },
    ]


def answer_messages(question: str, history: list[dict], chunks: list[Retrieved]) -> list[dict]:
    """System rules, recent history as real chat turns, then context + question."""
    context = "\n\n".join(
        f"[{i}] (source: {c.source}, page {c.page})\n{c.text}" for i, c in enumerate(chunks, 1)
    )
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        *history,
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
