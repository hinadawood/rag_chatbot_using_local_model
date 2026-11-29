"""Block 5: interactive chat loop and output formatting."""
from .agent import TurnResult, run_turn
from .config import Settings
from .ingest import ingest_all
from .llm import LLMError
from .store import get_collection

LINE = "=" * 78
THIN = "-" * 78


def format_turn(question: str, result: TurnResult) -> str:
    """Fixed-layout output: user input, each search attempt with full LLM context, final reply."""
    out = [LINE, f"[USER INPUT]\n{question}"]
    for n, a in enumerate(result.attempts, 1):
        out += [LINE, f"[SEARCH ATTEMPT {n}] standalone query: {a.query}"]
        for i, c in enumerate(a.chunks, 1):
            out.append(
                f"  chunk {i}: {c.source} p.{c.page}  "
                f"rerank={c.rerank_score:.3f}  distance={c.distance:.3f}"
            )
        out.append(THIN)
        out.append("[FULL CONTEXT SENT TO LLM]")
        for m in a.messages:
            out.append(f"<{m['role']}>\n{m['content']}")
        out += [THIN, f"[LLM RESPONSE]\n{a.reply}"]
    out += [LINE, f"[FINAL ANSWER] ({'found' if result.found else 'not found'})\n{result.answer}", LINE]
    return "\n".join(out)

# Interactive chat loop

# Chat: the whole session, until the user types exit.
# Turn: one question and its final answer. history keeps the last 3.
# Attempt: one search inside a turn [method: run_turn(question, history)], numbered by attempt_no (0, 1, 2).

def chat_loop(settings: Settings) -> None:
    # make sure there is an index to search
    if get_collection(settings).count() == 0:
        if input("The index is empty. Ingest the PDFs now? [y/N] ").strip().lower() != "y":
            print("Run `uv run main.py ingest` first.")
            return
        print(f"Stored {ingest_all(settings)} chunks.")

    print("RAG chatbot ready. Type 'exit' to quit.")
    history: list[dict] = []
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            result = run_turn(settings, question, history)
        except LLMError as exc:
            print(f"Error: {exc}")
            continue
        print(format_turn(question, result))
        # only the user question and the final reply go into history
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result.answer},
        ]
        history = history[-settings.history_turns * 2 :]
