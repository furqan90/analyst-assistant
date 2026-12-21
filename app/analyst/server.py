"""HTTP front of the agent: POST /ask."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import tracing
from .agent import AnalystAgent

logging.basicConfig(level=logging.INFO)
_agent: AnalystAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent
    tracing.init()
    _agent = AnalystAgent()
    yield
    tracing.shutdown()


app = FastAPI(title="Analyst assistant", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str
    analyst_id: str = "anonymous"
    session_id: str | None = None
    sensitivity: list[str] = Field(default_factory=lambda: ["public"])


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return _agent.ask(req.question, analyst_id=req.analyst_id, sensitivity=req.sensitivity,
                      session_id=req.session_id)


@app.get("/health")
def health() -> dict:
    return {"ok": True}
