# agent-langgraph-demo

Multi-agent research + writing system built with **LangGraph**. A supervisor routes between a research agent (Wikipedia + DuckDuckGo), a writer agent that synthesizes findings, and a reviewer agent that validates output and requests revisions when needed.

```
START → Supervisor → Research Agent (tool loop)
                   → Supervisor → Writer Agent → Reviewer Agent ──APPROVED──→ END
                                       ↑                        │
                                       └───── REVISION_NEEDED ──┘ (max 2 rounds)
```

---

## Architecture

| Component | Role |
|---|---|
| **Supervisor** | Deterministic router — no LLM, no tokens wasted. Reads state and routes: research → writer |
| **Research Agent** | Self-contained tool loop (up to 4 rounds). Calls Wikipedia + DuckDuckGo, returns clean text to global state |
| **Writer Agent** | Receives sanitized messages, synthesizes into a structured response |
| **Reviewer Agent** | Evaluates writer output against completeness, accuracy, structure, and actionability. Approves or requests a specific revision (max 2 rounds) |

**Why deterministic supervisor?** An LLM-based supervisor short-circuited the pipeline when research results were complete — it skipped the writer and went straight to FINISH. Deterministic routing is predictable, cheaper, and easier to debug.

**Why local tool loop?** `tool_use` blocks must be paired with their `tool_result`. If intermediate tool messages leaked into global state, downstream agents would receive orphaned `tool_use` blocks and Claude would return a 400 error. Keeping the loop local solves this cleanly.

**Why a reviewer?** The writer produces a first draft. The reviewer enforces quality criteria explicitly — if the draft is incomplete or inaccurate relative to the research, it sends back structured FEEDBACK for one or two revision rounds before auto-approving.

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
LangGraph is an open-source AI agent orchestration framework created by LangChain.
It models agent logic as a directed graph of nodes, edges, and shared state...
------------------------------------------------------------

[WRITER]
# LangGraph: What It Is and the Problems It Solves

LangGraph is an open-source AI agent orchestration framework built by LangChain...
------------------------------------------------------------

[REVIEWER]
VERDICT: APPROVED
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

## Docker

```bash
docker compose up --build
```

API disponible en `http://localhost:8000`. El `.env` se carga automáticamente vía `env_file`.

```bash
# build manual
docker build -t agent-langgraph-demo .
docker run --env-file .env -p 8000:8000 agent-langgraph-demo
```

---

## API (FastAPI)

Start the server:

```bash
uvicorn api:app --reload --port 8000
```

### `POST /run`

```bash
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LangGraph and what problems does it solve?"}'
```

Response:

```json
{
  "question": "What is LangGraph and what problems does it solve?",
  "answer": "# LangGraph: What It Is...",
  "steps": [
    { "agent": "research", "content": "..." },
    { "agent": "writer",   "content": "..." },
    { "agent": "reviewer", "content": "VERDICT: APPROVED" }
  ],
  "revision_count": 0,
  "duration_ms": 12430
}
```

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

Interactive docs: `http://localhost:8000/docs`

---

## Project structure

```
agent-langgraph-demo/
├── graph.py            # StateGraph + all nodes + tools
├── run.py              # CLI entry point
├── api.py              # FastAPI server (POST /run, POST /run/stream, GET /health)
├── Dockerfile
├── docker-compose.yml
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
Claude requires conversations to end with a HumanMessage. When the writer or reviewer receives state ending with an AIMessage, a routing HumanMessage is appended before calling the LLM.

**4. Message sanitization**
`_clean_messages()` strips all `ToolMessage` and `tool_use` blocks before the writer and reviewer see the state, preventing mismatched tool_use/tool_result errors.

**5. Reviewer revision loop**
Max 2 revision rounds. On the third call the reviewer auto-approves regardless of quality — this bounds token spend and prevents infinite loops. The revision count is tracked in `State.revision_count`.
