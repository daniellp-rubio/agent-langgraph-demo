"""
FastAPI server for the LangGraph multi-agent system.

Endpoints:
    POST /run         — run the full pipeline, return complete result
    POST /run/stream  — stream each agent step via Server-Sent Events
    GET  /health      — liveness check

Usage:
    uvicorn api:app --reload --port 8000
    curl -X POST http://localhost:8000/run -H "Content-Type: application/json" -d '{"question": "What is LangGraph?"}'
    curl -N -X POST http://localhost:8000/run/stream -H "Content-Type: application/json" -d '{"question": "What is LangGraph?"}'
"""

import json
import time
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from graph import graph

app = FastAPI(
    title="agent-langgraph-demo",
    description="Multi-agent research + writing system (LangGraph supervisor pattern)",
    version="0.1.0",
)


class RunRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=500, examples=["What is LangGraph?"])


class AgentStep(BaseModel):
    agent: str
    content: str


class RunResponse(BaseModel):
    question: str
    answer: str
    steps: list[AgentStep]
    revision_count: int
    duration_ms: int


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _stream_graph(question: str) -> AsyncGenerator[str, None]:
    state: dict = {
        "messages": [HumanMessage(content=question)],
        "next": "",
        "revision_count": 0,
    }
    n_seen = 0
    try:
        for step in graph.stream(state, stream_mode="values"):
            msgs = step.get("messages", [])
            for msg in msgs[n_seen:]:
                if isinstance(msg, AIMessage) and msg.content:
                    agent_name = getattr(msg, "name", None) or "agent"
                    content = msg.content if isinstance(msg.content, str) else str(msg.content)
                    yield _sse({"agent": agent_name, "content": content})
            n_seen = len(msgs)
    except Exception as exc:
        yield _sse({"error": str(exc)})
    yield _sse({"agent": "done", "content": ""})


@app.post("/run/stream")
def run_stream(body: RunRequest) -> StreamingResponse:
    return StreamingResponse(
        _stream_graph(body.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/run", response_model=RunResponse)
def run(body: RunRequest) -> Any:
    state: dict = {
        "messages": [HumanMessage(content=body.question)],
        "next": "",
        "revision_count": 0,
    }

    steps: list[AgentStep] = []
    final_answer = ""
    final_revision_count = 0
    t0 = time.perf_counter()

    try:
        n_printed = 0
        for step in graph.stream(state, stream_mode="values"):
            msgs = step.get("messages", [])
            for msg in msgs[n_printed:]:
                if isinstance(msg, AIMessage) and msg.content:
                    agent_name = getattr(msg, "name", None) or "agent"
                    content = msg.content if isinstance(msg.content, str) else str(msg.content)
                    steps.append(AgentStep(agent=agent_name, content=content))
                    if agent_name == "writer":
                        final_answer = content
            n_printed = len(msgs)
            if "revision_count" in step:
                final_revision_count = step["revision_count"]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    duration_ms = int((time.perf_counter() - t0) * 1000)

    return RunResponse(
        question=body.question,
        answer=final_answer,
        steps=steps,
        revision_count=final_revision_count,
        duration_ms=duration_ms,
    )
