# agent-langgraph-demo

Multi-agent research + writing system built with **LangGraph**. A supervisor routes between a research agent (Wikipedia + DuckDuckGo), a writer that synthesizes findings, and a reviewer that validates output and requests revisions when needed.

```
START → Supervisor → Research Agent (tool loop, up to 4 rounds)
                   → Supervisor → Writer Agent → Reviewer Agent ──APPROVED──→ END
                                      ↑                         │
                                      └──── REVISION_NEEDED ────┘ (max 2 rounds)
```

---

## Architecture

| Component | Role |
|---|---|
| **Supervisor** | Deterministic router — no LLM, no tokens wasted. Reads state and routes: research → writer |
| **Research Agent** | Self-contained tool loop (up to 4 rounds). Calls Wikipedia + DuckDuckGo, returns clean text to global state |
| **Writer Agent** | Receives sanitized messages, synthesizes into a structured markdown response |
| **Reviewer Agent** | Evaluates completeness, accuracy, structure, and actionability. Approves or sends back with specific FEEDBACK (max 2 rounds) |

**Why deterministic supervisor?** An LLM-based supervisor short-circuited the pipeline — when research results were complete, it went straight to FINISH and skipped the writer. Deterministic routing is predictable, cheaper, and easier to debug.

**Why local tool loop?** `tool_use` blocks must be paired with their `tool_result`. If intermediate tool messages leaked into global state, downstream agents would receive orphaned `tool_use` blocks and Claude returns a 400. Keeping the loop local solves this cleanly.

**Why a reviewer?** The writer produces a first draft. The reviewer enforces quality criteria explicitly — if the draft is incomplete relative to the research, it returns structured FEEDBACK for one or two revision rounds, then auto-approves to bound token spend.

---

## Stack

- **Python 3.12** + `uv`
- **LangGraph** — StateGraph + supervisor pattern
- **LangChain Anthropic** — `claude-sonnet-4-6`
- **FastAPI** + **uvicorn** — REST API with SSE streaming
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

**CLI:**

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
LangGraph is an open-source AI agent orchestration framework developed by LangChain.
It models agent workflows as directed graphs where each node is a Python function and
edges define the flow of execution — including conditional branches and cycles.

Key characteristics:
- Shared typed state (TypedDict) flows through all nodes
- Conditional edges enable dynamic routing based on state values
- Native support for tool calling, checkpointing, and multi-agent coordination
- Built on top of LangChain components but not limited to them

Problem it solves: traditional LLM pipelines are linear (A → B → C). Real agent
systems need loops (retry on failure), branches (route based on output), and shared
memory across steps. LangGraph provides the graph abstraction that makes this
composable and observable.
------------------------------------------------------------

[WRITER]
# LangGraph: What It Is and the Problems It Solves

## What Is LangGraph?

LangGraph is an open-source framework for building **stateful, multi-actor AI agent
systems** modeled as directed graphs. Developed by LangChain, it extends beyond
linear prompt chains to support the dynamic, cyclical workflows that production agent
systems require.

## Core Concepts

**State** is a typed dictionary shared across all nodes. Every node reads from and
writes to the same state object, making data flow explicit and auditable.

**Nodes** are Python functions. Each node receives the current state and returns a
partial update — only the keys it touches.

**Edges** connect nodes. Conditional edges let a node's output determine which node
runs next, enabling branching and loops without imperative control flow.

## Problems It Solves

**1. Linear chains can't loop.** When an agent needs to retry a tool call or
validate its own output, a linear pipeline has no mechanism for this. LangGraph
models this as a cycle with a termination condition.

**2. Multi-agent coordination is hard.** Passing context between specialized agents
(researcher, writer, reviewer) requires shared state and explicit routing. LangGraph's
StateGraph and supervisor pattern handle this out of the box.

**3. Tool call lifecycle management.** `tool_use` blocks must be paired with
`tool_result` responses. LangGraph's message accumulator (`add_messages`) and
explicit state control make it possible to isolate tool loops inside individual nodes.

**4. Observability.** Every node transition, state mutation, and tool invocation is
traceable via LangSmith with zero code changes — just set the env vars.

## When to Use LangGraph

Use LangGraph when your agent needs: loops, conditional branching, multiple
specialized sub-agents, or persistent state across multiple turns. For simple
single-shot LLM calls, it's overkill.
------------------------------------------------------------

[REVIEWER]
VERDICT: APPROVED
The response fully answers the original question. Covers what LangGraph is, its core
abstractions (state, nodes, edges), the specific problems it solves, and includes
guidance on when to use it. Structure is clear and appropriate for a technical
audience.
------------------------------------------------------------
```

---

## API (FastAPI)

Start the server:

```bash
uvicorn api:app --reload --port 8000
```

### `POST /run` — full result

```bash
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LangGraph and what problems does it solve?"}'
```

```json
{
  "question": "What is LangGraph and what problems does it solve?",
  "answer": "# LangGraph: What It Is and the Problems It Solves\n\n...",
  "steps": [
    { "agent": "research", "content": "LangGraph is an open-source..." },
    { "agent": "writer",   "content": "# LangGraph: What It Is..." },
    { "agent": "reviewer", "content": "VERDICT: APPROVED\nThe response fully answers..." }
  ],
  "revision_count": 0,
  "duration_ms": 14320
}
```

### `POST /run/stream` — SSE streaming

Each agent emits an event as it completes. Useful for progressive UI rendering.

```bash
curl -N -X POST http://localhost:8000/run/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LangGraph and what problems does it solve?"}'
```

```
data: {"agent": "research", "content": "LangGraph is an open-source..."}

data: {"agent": "writer", "content": "# LangGraph: What It Is..."}

data: {"agent": "reviewer", "content": "VERDICT: APPROVED..."}

data: {"agent": "done", "content": ""}
```

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

Interactive docs: `http://localhost:8000/docs`

---

## Docker

```bash
docker compose up --build
# API available at http://localhost:8000
```

`.env` is loaded automatically via `env_file` in `docker-compose.yml`.

```bash
# Manual build
docker build -t agent-langgraph-demo .
docker run --env-file .env -p 8000:8000 agent-langgraph-demo
```

---

## Tests

```bash
uv sync --group dev
pytest tests/ -v
```

```
tests/test_api.py::test_health PASSED
tests/test_api.py::test_run_returns_expected_shape PASSED
tests/test_api.py::test_run_includes_all_agent_steps PASSED
tests/test_api.py::test_run_rejects_short_question PASSED
tests/test_api.py::test_run_rejects_long_question PASSED
tests/test_api.py::test_run_stream_returns_sse_events PASSED
tests/test_graph.py::test_extract_text_passthrough_str PASSED
tests/test_graph.py::test_extract_text_from_dict_blocks PASSED
tests/test_graph.py::test_extract_text_ignores_non_text_blocks PASSED
tests/test_graph.py::test_clean_messages_drops_tool_messages PASSED
tests/test_graph.py::test_clean_messages_strips_tool_use_from_ai PASSED
tests/test_graph.py::test_clean_messages_drops_ai_with_no_text PASSED
tests/test_graph.py::test_clean_messages_keeps_human_messages PASSED
tests/test_graph.py::test_supervisor_routes_to_research_initially PASSED
tests/test_graph.py::test_supervisor_routes_to_writer_after_research PASSED
tests/test_graph.py::test_supervisor_route_fn PASSED
tests/test_graph.py::test_reviewer_route_fn_finish PASSED
tests/test_graph.py::test_reviewer_route_fn_revision PASSED
tests/test_graph.py::test_research_agent_returns_named_message PASSED
tests/test_graph.py::test_research_agent_runs_tool_loop PASSED
tests/test_graph.py::test_writer_agent_returns_named_message PASSED
tests/test_graph.py::test_writer_agent_uses_revision_prompt_on_retry PASSED
tests/test_graph.py::test_reviewer_agent_approves PASSED
tests/test_graph.py::test_reviewer_agent_requests_revision PASSED
tests/test_graph.py::test_reviewer_agent_auto_approves_at_max_revisions PASSED

25 passed in 5.48s
```

All tests mock the LLM — no API calls, no latency.

---

## Project structure

```
agent-langgraph-demo/
├── graph.py            # StateGraph: supervisor + research + writer + reviewer
├── run.py              # CLI entry point
├── api.py              # FastAPI: /run, /run/stream, /health
├── tests/
│   ├── conftest.py     # env setup before imports
│   ├── test_graph.py   # node logic, helpers, routing (19 tests)
│   └── test_api.py     # FastAPI endpoints (6 tests)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .env.example
└── .gitignore
```

---

## Observability (LangSmith)

LangGraph auto-instruments when these env vars are set — no code changes required:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__...        # free at smith.langchain.com
LANGCHAIN_PROJECT=agent-langgraph-demo
```

Every node transition, tool call, and LLM invocation becomes a traceable step.

---

## Key design decisions

**1. Deterministic supervisor, not LLM-based**
Tested an LLM supervisor first. When research output was complete, it went straight to FINISH and skipped the writer. Deterministic routing is predictable, costs zero tokens, and is trivial to debug.

**2. Tool loop is local to research_agent**
Tool calls must be paired with tool results in the same message sequence. Keeping the loop local prevents orphaned `tool_use` blocks from reaching the writer or reviewer, which would cause a Claude 400 error.

**3. HumanMessage injection before each LLM call**
Claude requires the conversation to end with a HumanMessage. Writer and reviewer append a routing prompt before calling the LLM when the last message is an AIMessage.

**4. `_clean_messages()` sanitizes global state**
Before the writer and reviewer see state, `_clean_messages()` strips all `ToolMessage` and `tool_use` content blocks. This prevents the `tool_use`/`tool_result` mismatch error regardless of how many tool calls the research agent made.

**5. Reviewer revision cap at `_MAX_REVISIONS = 2`**
Bounds token spend and prevents infinite loops. On the third reviewer call, it auto-approves regardless of quality — a deliberate trade-off between output quality and cost control.
