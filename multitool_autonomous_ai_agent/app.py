"""Interactive command-line entry point for the tool-calling research agent."""

from __future__ import annotations

import argparse

from agent import ResearchAgent
from config import ConfigurationError, load_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask questions using web search, safe calculations, and local text files."
    )
    return parser.parse_args()


def main() -> int:
    parse_args()
    try:
        settings = load_settings()
        agent = ResearchAgent.from_settings(settings)
    except (ConfigurationError, RuntimeError) as exc:
        print(f"Configuration error: {exc}")
        return 2

    print("Research agent ready. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0
        if not question:
            continue

        agent.run(question)


if __name__ == "__main__":
    raise SystemExit(main())
