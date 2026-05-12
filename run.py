"""
CLI entry point for the LangGraph multi-agent system.

Usage:
    python run.py "What is LangGraph and how does it compare to AutoGen?"
    python run.py  # uses default question
"""

import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Load .env before importing anything that reads env vars at module level
_env = Path(__file__).parent / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            _k, _v = _k.strip(), _v.strip().strip('"').strip("'")
            if _k and not os.environ.get(_k):
                os.environ[_k] = _v

from langchain_core.messages import AIMessage, HumanMessage

from graph import graph

_SEPARATOR = "-" * 60
_DEFAULT_QUESTION = "What is LangGraph and what problems does it solve for AI agent systems?"


def run(question: str) -> None:
    print(f"\n{_SEPARATOR}")
    print(f"  Question: {question}")
    print(_SEPARATOR)

    state = {"messages": [HumanMessage(content=question)], "next": "", "revision_count": 0}

    n_printed = 0  # track how many messages we've already printed
    for step in graph.stream(state, stream_mode="values"):
        msgs = step.get("messages", [])
        new_msgs = msgs[n_printed:]
        for msg in new_msgs:
            if isinstance(msg, AIMessage) and msg.content:
                agent_name = getattr(msg, "name", "agent") or "agent"
                print(f"\n[{agent_name.upper()}]")
                print(msg.content)
                print(_SEPARATOR)
        n_printed = len(msgs)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else _DEFAULT_QUESTION
    run(question)
