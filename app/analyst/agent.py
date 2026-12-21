"""The agent: an OpenAI model in a LangGraph tool loop. Step 1 gives it one tool, search_filings."""
from __future__ import annotations

import datetime as dt
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from . import tracing
from .config import settings
from .embeddings import get_embedder
from .evidence import compose
from .store import client
from .tools.search_filings import SourceRegistry, make_search_filings

SYSTEM_PROMPT = """You are an analyst assistant for corporate ownership and SEC filings. Today is {today}.

How to work:
- Use search_filings to find evidence before answering. Search more than once when the question has parts,
  and narrow with tickers, forms, Items and dates when the question names them.
- Every factual claim about a company must cite the passages it comes from, like [S3] or [S1, S4].
  Cite only ids that a tool returned, each one listed (write [S10, S11, S12], not ranges). Do not state company facts from memory.
- If the filings don't answer the question, say what you searched and that you found nothing.
- Be concise: lead with the answer, then the supporting points, each cited."""


def build_graph(llm, tools):
    model = llm.bind_tools(tools)

    def call_model(state: MessagesState) -> dict[str, Any]:
        return {"messages": [model.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # tool calls -> tools, otherwise -> END
    graph.add_edge("tools", "agent")
    return graph.compile()


class AnalystAgent:
    def __init__(self, llm=None, os_client=None, embedder=None):
        s = settings()
        self.llm = llm or ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key or None)
        self.os_client = os_client or client()
        self.embedder = embedder or get_embedder()

    def ask(self, question: str, analyst_id: str = "anonymous", sensitivity: list[str] | None = None,
            session_id: str | None = None) -> dict[str, Any]:
        with tracing.attributes(user_id=analyst_id, session_id=session_id):
            return self._ask(question, sensitivity or ["public"])

    @tracing.trace_agent(name="analyst-assistant", tags=["step-1"])
    def _ask(self, question: str, sensitivity: list[str]) -> dict[str, Any]:
        registry = SourceRegistry()
        tools = [make_search_filings(self.os_client, self.embedder, registry, sensitivity, settings().top_k)]
        graph = build_graph(self.llm, tools)
        messages = [SystemMessage(SYSTEM_PROMPT.format(today=dt.date.today().isoformat())), HumanMessage(question)]
        result = graph.invoke({"messages": messages},
                              config={"callbacks": tracing.callbacks(), "recursion_limit": 16})
        final = result["messages"][-1]
        answer = final.content if isinstance(final.content, str) else "".join(
            part.get("text", "") for part in final.content if isinstance(part, dict))
        return compose(answer, registry.by_id)
