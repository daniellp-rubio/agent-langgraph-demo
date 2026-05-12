# agent-langgraph-demo

Multi-agent research + writing system built with **LangGraph**. A supervisor routes between a research agent (Wikipedia + DuckDuckGo) and a writer agent that synthesizes findings into a structured response.

```
START → Supervisor → Research Agent (tool loop) → Supervisor → Writer Agent → END
```

---

## Architecture

| Component | Role |
|---|---|
| **Supervisor** | Deterministic router — no LLM, no tokens wasted. Reads state and routes: research → writer → END |
| **Research Agent** | Self-contained tool loop (up to 5 rounds). Calls Wikipedia and DuckDuckGo, returns clean text to global state |
| **Writer Agent** | Receives sanitized messages, synthesizes into a structured markdown response |

**Why deterministic supervisor?** An LLM-based supervisor short-circuited the pipeline when research results were complete — it skipped the writer and went straight to FINISH. Deterministic routing is predictable, cheaper, and easier to debug.

**Why local tool loop?** `tool_use` blocks must be paired with their `tool_result`. If intermediate tool messages leaked into global state, the writer would receive orphaned `tool_use` blocks and Claude would return a 400 error. Keeping the loop local solves this cleanly.

---

## Stack

- **Python 3.12** + `uv`
- **LangGraph** — StateGraph + supervisor pattern
- **LangChain Anthropic** — Claude claude-sonnet-4-6
- **Tools** — Wikipedia REST API + DuckDuckGo (`ddgs`) — no API keys required

---

## Setup

```bash
git clone https://github.com/daniellp-rubio/agent-langgraph-demo
cd agent-langgraph-demo
uv venv --python 3.12
uv sync
cp .env.example .env   # add ANTHROPIC_API_KEY
```

```bash
python run.py "What is LangGraph and what problems does it solve?"
```

---

## Real output

```
------------------------------------------------------------
  Question: What is LangGraph and what problems does it solve for AI agent systems?
------------------------------------------------------------

[RESEARCH]
# LangGraph: A Comprehensive Summary

LangGraph is an open-source AI agent orchestration framework created by LangChain.
It is designed to build, deploy, and manage complex, long-running, stateful AI agent
workflows. While built on top of LangChain, it goes significantly beyond LangChain's
original capabilities by introducing a graph-based execution model — meaning agent
logic is structured as a network of nodes, edges, and shared state rather than a
simple linear chain of steps.

It is trusted in production by major companies including Klarna, Uber, and J.P. Morgan.

[Core building blocks]
- Nodes — Individual units of work (call an LLM, run a tool, check a condition)
- Edges — Connections between nodes that define flow
- Conditional Edges — Dynamic branches based on current state
- State — Shared, persistent data structure every node reads from and writes to

[Problems LangGraph solves]
1. Uncontrolled agent autonomy — explicit, deterministic control flow
2. Poor state management — shared typed StateGraph
3. No loop support — native cyclic graphs for iterative tasks
4. Debugging complexity — checkpointing + LangSmith tracing
5. No human oversight — built-in human-in-the-loop pausing
6. Fragility in long tasks — persistence and resumable checkpoints
7. Multi-agent coordination — graph model maps naturally to supervisor patterns
------------------------------------------------------------

[WRITER]
# LangGraph: What It Is and the Problems It Solves

LangGraph is an open-source AI agent orchestration framework built by LangChain that
models workflows as a directed graph — a network of nodes, edges, and shared state —
giving developers precise control over how an AI agent thinks, decides, and acts.

Used in production by Klarna, Uber, and J.P. Morgan.

The foundational insight: real-world AI tasks are not linear. They require loops,
branching logic, retries, and the ability to revisit earlier steps. LangGraph captures
this with StateGraph — the primary abstraction developers work with.

[Key features]
- Persistent shared state across all nodes
- Native cycles and loops (unlike pipeline-only frameworks)
- Checkpointing for fault-tolerant long-running tasks
- Human-in-the-loop pausing at critical decision points
- Multi-agent hierarchies with supervisor pattern
- Real-time streaming
- LangSmith integration for step-by-step observability
------------------------------------------------------------
```

---

## Observability (LangSmith)

LangGraph auto-instruments when these env vars are set:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__...        # free at smith.langchain.com
LANGCHAIN_PROJECT=agent-langgraph-demo
```

Every node, tool call, and LLM invocation appears as a traceable step in LangSmith. No code changes required.

---

## Project structure

```
agent-langgraph-demo/
├── graph.py          # StateGraph + all nodes + tools
├── run.py            # CLI entry point
├── pyproject.toml
├── .env.example
└── .gitignore
```

---

## Key design decisions

**1. Supervisor is deterministic, not LLM-based**
Tried an LLM supervisor first. Problem: when research output was thorough, the LLM went to FINISH without passing through the writer. Deterministic routing fixed this with zero tokens spent on routing.

**2. Research tool loop is local**
Tool calls must be paired with tool results. Intermediate messages stay inside `research_agent` and never reach global state. Only the final clean text is returned as an `AIMessage(name="research")`.

**3. HumanMessage injection before LLM calls**
Claude requires conversations to end with a HumanMessage. When the writer receives state that ends with the research agent's AIMessage, a routing HumanMessage is appended before calling the LLM.

**4. Message sanitization in writer**
`_clean_messages()` strips all `ToolMessage` and `tool_use` blocks before the writer sees the state, preventing mismatched tool_use/tool_result errors.
