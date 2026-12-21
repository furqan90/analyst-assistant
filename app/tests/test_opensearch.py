"""Runs against a real OpenSearch (OPENSEARCH_URL / OPENSEARCH_PASSWORD); skipped when none is reachable."""
from pathlib import Path

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from analyst.agent import AnalystAgent
from analyst.config import settings
from analyst.edgar import Filing
from analyst.embeddings import get_embedder
from analyst.ingest import filing_docs
from analyst.store import SearchFilters, bulk_index, client, ensure_index, hybrid_search

HTML = (Path(__file__).parent / "fixtures" / "tenk_sample.html").read_text()


@pytest.fixture(scope="module")
def os_client():
    c = client()
    try:
        c.info()
    except Exception as exc:
        pytest.skip(f"no OpenSearch: {exc}")
    s = settings()
    if c.indices.exists(index=s.filings_index):
        c.indices.delete(index=s.filings_index)
    embedder = get_embedder()
    ensure_index(c, embedder.dims)
    filing = Filing(cik=123, ticker="CTSO", company="Contoso Holdings", form="10-K",
                    accession="0000000123-25-000001", filing_date="2025-08-01", report_date="2025-06-30",
                    primary_document="ctso-10k.htm")
    docs = filing_docs(filing, HTML, {"1", "1A", "1C", "7"})
    secret = dict(docs[1], chunk_id="note-1", doc_type="note", sensitivity="restricted",
                  text="Restricted analyst note: OFAC sanctions exposure is under internal review.")
    for d, v in zip(docs + [secret], embedder.embed([d["text"] for d in docs + [secret]])):
        d["embedding"] = v
    bulk_index(c, docs + [secret])
    c.indices.refresh(index=s.filings_index)
    yield c
    c.indices.delete(index=s.filings_index)


def search(c, text, **filters):
    return hybrid_search(c, text, get_embedder().embed([text])[0], SearchFilters(**filters), k=3)


def test_hybrid_search_finds_the_right_item(os_client):
    hits = search(os_client, "OFAC sanctions export controls")
    assert hits[0]["item"] == "1A"
    assert "embedding" not in hits[0]


def test_filters_by_item_and_ticker(os_client):
    assert {h["item"] for h in search(os_client, "ransomware vendor", items=["1C"])} == {"1C"}
    assert search(os_client, "ransomware", tickers=["NOPE"]) == []


def test_restricted_note_hidden_unless_allowed(os_client):
    assert all(h["sensitivity"] == "public" for h in search(os_client, "OFAC sanctions internal review"))
    allowed = search(os_client, "OFAC sanctions internal review", sensitivity=["public", "restricted"])
    assert any(h["chunk_id"] == "note-1" for h in allowed)


class ScriptedLLM(BaseChatModel):
    """Calls search_filings once, then answers citing what came back."""
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            msg = AIMessage("", tool_calls=[{"name": "search_filings", "id": "call-1",
                                             "args": {"query": "OFAC sanctions", "tickers": ["CTSO"]}}])
        else:
            assert "[S1]" in messages[-1].content
            msg = AIMessage("Contoso discloses OFAC sanctions risk [S1] and cites a made-up filing [S7].")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_agent_loop_cites_tool_sources(os_client):
    agent = AnalystAgent(llm=ScriptedLLM(), os_client=os_client, embedder=get_embedder())
    out = agent.ask("Does Contoso disclose sanctions risk?", analyst_id="t1")
    assert out["answer"] == "Contoso discloses OFAC sanctions risk [S1] and cites a made-up filing ."
    assert out["sources"][0]["item"] == "1A" and out["sources"][0]["url"].startswith("https://www.sec.gov/")
    assert any("S7" in w for w in out["warnings"])
