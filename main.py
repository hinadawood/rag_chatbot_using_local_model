"""Entry point.  uv run main.py ingest   |   uv run main.py chat"""
import argparse
import sys

from rag.chat import chat_loop
from rag.config import load_settings
from rag.ingest import ingest_all
from rag.llm import LLMError


def main() -> int:
    parser = argparse.ArgumentParser(description="Local RAG chatbot (LM Studio)")
    parser.add_argument("command", nargs="?", default="chat", choices=["ingest", "chat"])
    args = parser.parse_args()

    try:
        settings = load_settings()
        if args.command == "ingest":
            print(f"Stored {ingest_all(settings)} chunks in {settings.chroma_path}")
        else:
            chat_loop(settings)
    except (RuntimeError, FileNotFoundError, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
