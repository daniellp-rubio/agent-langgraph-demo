"""Tests for api.py — FastAPI endpoints. Graph is mocked; no real API calls."""
import json
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from api import app

client = TestClient(app)


def _mock_steps(question: str = "What is LangGraph?") -> list[dict]:
    """Simulates graph.stream output — messages accumulate across steps."""
    q = HumanMessage(content=question)
    research = AIMessage(content="Research findings about LangGraph.", name="research")
    writer = AIMessage(content="LangGraph is a Python framework for stateful agents.", name="writer")
    reviewer = AIMessage(content="VERDICT: APPROVED", name="reviewer")
    return [
        {"messages": [q, research], "next": "writer", "revision_count": 0},
        {"messages": [q, research, writer], "next": "", "revision_count": 0},
        {"messages": [q, research, writer, reviewer], "next": "finish", "revision_count": 0},
    ]


# ── /health ────────────────────────────────────────────────────────────────────


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ── POST /run ──────────────────────────────────────────────────────────────────


def test_run_returns_expected_shape():
    with patch("api.graph") as mock_graph:
        mock_graph.stream.return_value = iter(_mock_steps())
        resp = client.post("/run", json={"question": "What is LangGraph?"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["question"] == "What is LangGraph?"
    assert "LangGraph" in data["answer"]
    assert "steps" in data
    assert data["duration_ms"] >= 0


def test_run_includes_all_agent_steps():
    with patch("api.graph") as mock_graph:
        mock_graph.stream.return_value = iter(_mock_steps())
        resp = client.post("/run", json={"question": "What is LangGraph?"})

    agents = [s["agent"] for s in resp.json()["steps"]]
    assert agents == ["research", "writer", "reviewer"]


def test_run_rejects_short_question():
    resp = client.post("/run", json={"question": "Hi"})
    assert resp.status_code == 422


def test_run_rejects_long_question():
    resp = client.post("/run", json={"question": "x" * 501})
    assert resp.status_code == 422


# ── POST /run/stream ───────────────────────────────────────────────────────────


def test_run_stream_returns_sse_events():
    with patch("api.graph") as mock_graph:
        mock_graph.stream.return_value = iter(_mock_steps())
        resp = client.post("/run/stream", json={"question": "What is LangGraph?"})

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    data_lines = [l for l in resp.text.split("\n") if l.startswith("data:")]
    assert len(data_lines) >= 1

    last_event = json.loads(data_lines[-1][len("data: "):])
    assert last_event["agent"] == "done"
