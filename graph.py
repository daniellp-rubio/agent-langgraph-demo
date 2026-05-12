"""
Multi-agent research + writing system built with LangGraph.

Architecture:
    START → Supervisor → Research Agent (Wikipedia + DuckDuckGo tools)
                      → Writer Agent (synthesizes findings)
                      → Reviewer Agent (validates output, requests revision if needed)
                      → END

Supervisor routes deterministically to research then writer.
Research Agent runs its own tool loop and returns clean text only.
Writer Agent receives sanitized messages to avoid tool_use/tool_result mismatches.
Reviewer Agent evaluates writer output and either approves or sends back for revision (max 2 rounds).
"""

from typing import Annotated, Literal, TypedDict

import httpx
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# ── State ─────────────────────────────────────────────────────────────────────

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    next: str
    revision_count: int


# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def search_wikipedia(query: str) -> str:
    """Get a Wikipedia summary for a topic. Best for factual background information."""
    try:
        resp = httpx.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{query.replace(' ', '_')}",
            timeout=10,
            headers={"User-Agent": "agent-langgraph-demo/1.0"},
        )
        if resp.status_code == 200:
            d = resp.json()
            return f"{d.get('title', '')}\n\n{d.get('extract', 'No extract available.')}"
        return f"No Wikipedia page found for '{query}'"
    except Exception as e:
        return f"Wikipedia error: {e}"


@tool
def search_web(query: str) -> str:
    """Search the web for current information using DuckDuckGo."""
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        return "\n\n".join(f"[{r['title']}]\n{r['body']}" for r in results)
    except Exception as e:
        return f"Web search error: {e}"


_TOOLS = [search_wikipedia, search_web]
_TOOL_MAP = {t.name: t for t in _TOOLS}


# ── LLM ───────────────────────────────────────────────────────────────────────

_llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=2048)
_llm_with_tools = _llm.bind_tools(_TOOLS)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_text(content) -> str:
    """Extract plain text from an AIMessage content (str or list of content blocks)."""
    if isinstance(content, str):
        return content
    texts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(block["text"])
        elif hasattr(block, "type") and block.type == "text":
            texts.append(block.text)
    return "\n".join(texts)


def _clean_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """
    Strip tool_use/tool_result blocks from messages so they can be safely
    passed to a non-tool-enabled LLM call (e.g., the writer).
    """
    clean = []
    for msg in messages:
        if isinstance(msg, (ToolMessage,)):
            continue  # drop tool results
        if isinstance(msg, AIMessage):
            text = _extract_text(msg.content)
            if text:
                clean.append(AIMessage(content=text, name=getattr(msg, "name", None)))
        else:
            clean.append(msg)
    return clean


# ── Nodes ─────────────────────────────────────────────────────────────────────

def supervisor(state: State) -> dict:
    """
    Deterministic routing: research → writer.
    After writer, the reviewer takes over and handles its own loop.
    """
    agent_names = {
        getattr(m, "name", None)
        for m in state["messages"]
        if isinstance(m, AIMessage)
    }
    if "research" in agent_names:
        return {"next": "writer"}
    return {"next": "research"}


_RESEARCH_SYSTEM = """\
You are a research agent with access to Wikipedia and web search.
Use your tools to gather comprehensive, accurate information.
Search multiple times with different queries if needed.
When done gathering information, return a thorough summary of everything you found."""


def research_agent(state: State) -> dict:
    """Runs a self-contained tool loop. Returns a clean text-only AIMessage."""
    messages: list = [SystemMessage(content=_RESEARCH_SYSTEM), *state["messages"]]

    resp = _llm_with_tools.invoke(messages)

    for _ in range(4):
        messages.append(resp)
        if not resp.tool_calls:
            break
        for tc in resp.tool_calls:
            result = _TOOL_MAP[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
        resp = _llm_with_tools.invoke(messages)
    else:
        # Loop limit reached — messages already has 4 properly paired rounds.
        # Do NOT append resp (it has unprocessed tool_calls). Summarize what we have.
        resp = _llm.invoke(
            messages + [HumanMessage(content="Summarize all research findings in plain text.")]
        )

    return {"messages": [AIMessage(content=_extract_text(resp.content), name="research")]}


_WRITER_SYSTEM = """\
You are a writer agent. Based on the research findings in this conversation,
produce a clear, well-structured, and complete final response.
If a reviewer has provided FEEDBACK, address each point specifically in this revision.
Do not search for more information — only synthesize and write."""


def writer_agent(state: State) -> dict:
    """Receives sanitized messages to avoid tool_use/tool_result mismatches."""
    messages = [SystemMessage(content=_WRITER_SYSTEM), *_clean_messages(state["messages"])]
    # Claude requires the conversation to end with a human turn
    if not isinstance(messages[-1], HumanMessage):
        revision = state.get("revision_count", 0)
        prompt = (
            "Revise your response addressing the reviewer's feedback above."
            if revision > 0
            else "Based on the research above, write the final response."
        )
        messages.append(HumanMessage(content=prompt))
    resp = _llm.invoke(messages)
    return {"messages": [AIMessage(content=_extract_text(resp.content), name="writer")]}


_REVIEWER_SYSTEM = """\
You are a quality reviewer for a research writing system.
Evaluate the writer's response against these criteria:
1. Completeness — does it fully answer the original question?
2. Accuracy — is it consistent with the research findings in the conversation?
3. Structure — clear organization, appropriate length, no unnecessary filler?
4. Actionability — are key points specific enough to be useful?

Respond in this exact format:

VERDICT: APPROVED
(if all criteria pass)

OR:

VERDICT: REVISION_NEEDED
FEEDBACK: [specific, actionable instructions — what to add, fix, or cut]

Be strict. Only approve if the response genuinely answers the question well.
Only request revision for meaningful gaps — not minor style preferences."""

_MAX_REVISIONS = 2


def reviewer_agent(state: State) -> dict:
    """Evaluates writer output. Approves or sends back for revision (max _MAX_REVISIONS rounds)."""
    revision_count = state.get("revision_count", 0)

    if revision_count >= _MAX_REVISIONS:
        return {
            "messages": [AIMessage(content="VERDICT: APPROVED (max revisions reached)", name="reviewer")],
            "next": "finish",
        }

    messages = [SystemMessage(content=_REVIEWER_SYSTEM), *_clean_messages(state["messages"])]
    if not isinstance(messages[-1], HumanMessage):
        messages.append(HumanMessage(content="Review the writer's response above."))

    resp = _llm.invoke(messages)
    text = _extract_text(resp.content)

    if "VERDICT: APPROVED" in text:
        return {
            "messages": [AIMessage(content=text, name="reviewer")],
            "next": "finish",
        }
    return {
        "messages": [AIMessage(content=text, name="reviewer")],
        "next": "writer",
        "revision_count": revision_count + 1,
    }


def _supervisor_route(state: State) -> Literal["research", "writer"]:
    return state.get("next", "research")  # type: ignore[return-value]


def _reviewer_route(state: State) -> Literal["writer", "__end__"]:
    return "__end__" if state.get("next") == "finish" else "writer"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build() -> StateGraph:
    g = StateGraph(State)

    g.add_node("supervisor", supervisor)
    g.add_node("research", research_agent)
    g.add_node("writer", writer_agent)
    g.add_node("reviewer", reviewer_agent)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", _supervisor_route, {
        "research": "research",
        "writer": "writer",
    })
    g.add_edge("research", "supervisor")
    g.add_edge("writer", "reviewer")
    g.add_conditional_edges("reviewer", _reviewer_route, {
        "writer": "writer",
        "__end__": END,
    })

    return g.compile()


graph = build()
