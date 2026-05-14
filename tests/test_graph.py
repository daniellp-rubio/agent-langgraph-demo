"""Tests for graph.py — helpers, nodes, and routing logic. No real API calls."""
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from graph import (
    State,
    _MAX_REVISIONS,
    _clean_messages,
    _extract_text,
    _reviewer_route,
    _supervisor_route,
    research_agent,
    reviewer_agent,
    supervisor,
    writer_agent,
)


# ── helpers ────────────────────────────────────────────────────────────────────


def test_extract_text_passthrough_str():
    assert _extract_text("hello") == "hello"


def test_extract_text_from_dict_blocks():
    blocks = [{"type": "text", "text": "line one"}, {"type": "text", "text": "line two"}]
    assert _extract_text(blocks) == "line one\nline two"


def test_extract_text_ignores_non_text_blocks():
    blocks = [{"type": "tool_use", "id": "x"}, {"type": "text", "text": "only this"}]
    assert _extract_text(blocks) == "only this"


def test_clean_messages_drops_tool_messages():
    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="research text", name="research"),
        ToolMessage(content="tool result", tool_call_id="tc1"),
    ]
    result = _clean_messages(msgs)
    assert len(result) == 2
    assert not any(isinstance(m, ToolMessage) for m in result)


def test_clean_messages_strips_tool_use_from_ai():
    msgs = [AIMessage(content=[{"type": "tool_use", "id": "x"}, {"type": "text", "text": "text part"}])]
    result = _clean_messages(msgs)
    assert len(result) == 1
    assert result[0].content == "text part"


def test_clean_messages_drops_ai_with_no_text():
    msgs = [AIMessage(content=[{"type": "tool_use", "id": "x"}])]
    assert _clean_messages(msgs) == []


def test_clean_messages_keeps_human_messages():
    msgs = [HumanMessage(content="original question")]
    result = _clean_messages(msgs)
    assert len(result) == 1
    assert result[0].content == "original question"


# ── supervisor ─────────────────────────────────────────────────────────────────


def test_supervisor_routes_to_research_initially():
    state: State = {"messages": [HumanMessage(content="q")], "next": "", "revision_count": 0}
    assert supervisor(state)["next"] == "research"


def test_supervisor_routes_to_writer_after_research():
    state: State = {
        "messages": [HumanMessage(content="q"), AIMessage(content="findings", name="research")],
        "next": "",
        "revision_count": 0,
    }
    assert supervisor(state)["next"] == "writer"


def test_supervisor_route_fn():
    assert _supervisor_route({"messages": [], "next": "research", "revision_count": 0}) == "research"
    assert _supervisor_route({"messages": [], "next": "writer", "revision_count": 0}) == "writer"


def test_reviewer_route_fn_finish():
    assert _reviewer_route({"messages": [], "next": "finish", "revision_count": 0}) == "__end__"


def test_reviewer_route_fn_revision():
    assert _reviewer_route({"messages": [], "next": "writer", "revision_count": 1}) == "writer"


# ── research_agent ─────────────────────────────────────────────────────────────


def _mock_resp(content: str, tool_calls: list | None = None) -> MagicMock:
    r = MagicMock()
    r.content = content
    r.tool_calls = tool_calls or []
    return r


def test_research_agent_returns_named_message():
    with patch("graph._llm_with_tools") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp("LangGraph is a framework for stateful agents.")
        state: State = {"messages": [HumanMessage(content="What is LangGraph?")], "next": "", "revision_count": 0}
        result = research_agent(state)

    assert len(result["messages"]) == 1
    msg = result["messages"][0]
    assert isinstance(msg, AIMessage)
    assert msg.name == "research"
    assert "LangGraph" in msg.content


def test_research_agent_runs_tool_loop():
    tool_call = {"id": "tc_1", "name": "search_wikipedia", "args": {"query": "LangGraph"}}
    mock_tool = MagicMock()
    mock_tool.invoke.return_value = "Wikipedia snippet about LangGraph"

    with patch("graph._llm_with_tools") as mock_llm, \
         patch("graph._TOOL_MAP", {"search_wikipedia": mock_tool}):
        mock_llm.invoke.side_effect = [
            _mock_resp("", tool_calls=[tool_call]),
            _mock_resp("Research complete."),
        ]
        state: State = {"messages": [HumanMessage(content="What is LangGraph?")], "next": "", "revision_count": 0}
        result = research_agent(state)

    assert mock_llm.invoke.call_count == 2
    assert mock_tool.invoke.call_count == 1
    assert result["messages"][0].name == "research"


# ── writer_agent ───────────────────────────────────────────────────────────────


def test_writer_agent_returns_named_message():
    with patch("graph._llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp("Here is the final structured answer.")
        state: State = {
            "messages": [HumanMessage(content="q"), AIMessage(content="research", name="research")],
            "next": "writer",
            "revision_count": 0,
        }
        result = writer_agent(state)

    msg = result["messages"][0]
    assert isinstance(msg, AIMessage)
    assert msg.name == "writer"
    assert "final structured answer" in msg.content


def test_writer_agent_uses_revision_prompt_on_retry():
    with patch("graph._llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp("Revised answer.")
        state: State = {
            "messages": [
                HumanMessage(content="q"),
                AIMessage(content="research", name="research"),
                AIMessage(content="draft", name="writer"),
                AIMessage(content="VERDICT: REVISION_NEEDED\nFEEDBACK: Add examples.", name="reviewer"),
            ],
            "next": "writer",
            "revision_count": 1,
        }
        writer_agent(state)

    call_msgs = mock_llm.invoke.call_args[0][0]
    last_human = next((m for m in reversed(call_msgs) if isinstance(m, HumanMessage)), None)
    assert last_human is not None
    assert "revis" in last_human.content.lower()


# ── reviewer_agent ─────────────────────────────────────────────────────────────


def _reviewer_state(revision_count: int = 0) -> State:
    return {
        "messages": [
            HumanMessage(content="q"),
            AIMessage(content="research", name="research"),
            AIMessage(content="final answer", name="writer"),
        ],
        "next": "",
        "revision_count": revision_count,
    }


def test_reviewer_agent_approves():
    with patch("graph._llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp("VERDICT: APPROVED\nAll criteria satisfied.")
        result = reviewer_agent(_reviewer_state())

    assert result["next"] == "finish"
    assert "VERDICT: APPROVED" in result["messages"][0].content


def test_reviewer_agent_requests_revision():
    with patch("graph._llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp("VERDICT: REVISION_NEEDED\nFEEDBACK: Add concrete examples.")
        result = reviewer_agent(_reviewer_state(revision_count=0))

    assert result["next"] == "writer"
    assert result["revision_count"] == 1


def test_reviewer_agent_auto_approves_at_max_revisions():
    result = reviewer_agent(_reviewer_state(revision_count=_MAX_REVISIONS))
    assert result["next"] == "finish"
    assert "max revisions reached" in result["messages"][0].content
