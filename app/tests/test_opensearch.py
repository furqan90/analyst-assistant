"""Runs against a real OpenSearch (OPENSEARCH_URL / OPENSEARCH_PASSWORD); skipped when none is reachable.

OpenSearch calls a stand-in for OpenAI on this machine. TEST_HOST is this machine's name as the OpenSearch container
sees it (default: host.docker.internal, right for Docker Desktop)."""
import hashlib
import os
import threading
from pathlib import Path

import fake_openai
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from analyst.agent import AnalystAgent
from analyst.config import settings
from analyst.edgar import Filing
from analyst.ingest import filing_docs
from analyst.items import html_to_text, split_tenk
from analyst.model import ensure_model, model_name, remove_model, update_key
from analyst.store import SearchFilters, client, ensure_index, hybrid_search, index_filing, switch_alias

HTML = (Path(__file__).parent / "fixtures" / "tenk_sample.html").read_text()
FILING = Filing(cik=123, ticker="CTSO", company="Contoso Holdings", form="10-K",
                accession="0000000123-25-000001", filing_date="2025-08-01", report_date="2025-06-30",
                primary_document="ctso-10k.htm")
DOCS = filing_docs(FILING, HTML, {"1", "1A", "1C", "7"})
SECRET = dict(DOCS[1], chunk_id="note-1", doc_type="note", accession="note-1", sensitivity="restricted",
              text="Restricted analyst note: OFAC sanctions exposure is under internal review.")
# Lets OpenSearch call a private address, which it refuses by default. Put back afterwards.
ALLOW = {"plugins.ml_commons.connector.private_ip_enabled": True,
         "plugins.ml_commons.trusted_connector_endpoints_regex": ["^https?://.*/v1/embeddings$"]}


@pytest.fixture(scope="module")
def openai():
    server = fake_openai.start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def remove_everything(c):
    s = settings()
    c.indices.delete(index=f"{s.filings_index},{s.filings_index}-next", ignore_unavailable=True)
    remove_model(c, model_name())
    for path in (f"_ingest/pipeline/{s.ingest_pipeline}", f"_search/pipeline/{s.search_pipeline}-blend",
                 f"_search/pipeline/{s.search_pipeline}-rrf"):
        c.transport.perform_request("DELETE", f"/{path}", params={"ignore": 404})


@pytest.fixture(scope="module")
def os_client(openai):
    c = client()
    try:
        c.info()
    except Exception as exc:
        pytest.skip(f"no OpenSearch: {exc}")
    before = c.cluster.get_settings(flat_settings=True)["persistent"]
    c.cluster.put_settings(body={"persistent": ALLOW})
    settings().embeddings_url = f"http://{os.environ.get('TEST_HOST', 'host.docker.internal')}:{openai.server_port}/v1/embeddings"
    try:
        remove_everything(c)
        ensure_index(c, ensure_model(c))
        index_filing(c, DOCS)
        index_filing(c, [SECRET])
        yield c
    finally:
        remove_everything(c)
        c.cluster.put_settings(body={"persistent": {k: before.get(k) for k in ALLOW}})


def search(c, text, ranking=None, **filters):
    return hybrid_search(c, text, SearchFilters(**filters), k=3, ranking=ranking)


def test_hybrid_search_finds_the_right_item(os_client):
    hits = search(os_client, "OFAC sanctions export controls")
    assert hits[0]["item"] == "1A"
    assert "text_semantic_info" not in hits[0]


def test_filters_by_item_and_ticker(os_client):
    assert {h["item"] for h in search(os_client, "ransomware vendor", items=["1C"])} == {"1C"}
    assert search(os_client, "ransomware", tickers=["NOPE"]) == []


def test_restricted_note_hidden_unless_allowed(os_client):
    assert all(h["sensitivity"] == "public" for h in search(os_client, "OFAC sanctions internal review"))
    allowed = search(os_client, "OFAC sanctions internal review", sensitivity=["public", "restricted"])
    assert any(h["chunk_id"] == "note-1" for h in allowed)


@pytest.mark.parametrize("ranking", ["blend", "rrf"])
def test_both_rankings_respect_the_filters(os_client, ranking):
    hits = search(os_client, "OFAC sanctions internal review", ranking=ranking, items=["1A"])
    assert hits and {(h["item"], h["sensitivity"]) for h in hits} == {("1A", "public")}


def test_chunks_carry_their_provenance(os_client):
    sections = {s.item: s.text for s in split_tenk(html_to_text(HTML))}
    hits = search(os_client, "ransomware vendor")
    for hit in hits:
        assert sections[hit["item"]][hit["char_start"]:hit["char_end"]] == hit["text"]
        assert hit["fingerprint"].startswith("SHA-256@2.16.0:")
        assert hit["source_sha256"] == hashlib.sha256(HTML.encode()).hexdigest()


def test_reload_embeds_only_what_changed_and_drops_leftovers(os_client, openai):
    openai.texts.clear()
    index_filing(os_client, DOCS)
    assert openai.texts == []
    changed = [dict(DOCS[0], text=DOCS[0]["text"] + " One more sentence.")] + DOCS[1:-1]
    index_filing(os_client, changed)
    assert openai.texts == [changed[0]["text"]]
    left = os_client.count(index=settings().filings_index, body={"query": {"term": {"accession": FILING.accession}}})
    assert left["count"] == len(DOCS) - 1
    index_filing(os_client, DOCS)


def test_new_openai_key_reaches_opensearch(os_client, openai):
    s, old = settings(), settings().openai_api_key
    try:
        s.openai_api_key = "a-newer-fake-key"
        update_key(os_client)
        openai.keys.clear()
        assert search(os_client, "ransomware")
        assert openai.keys == {"Bearer a-newer-fake-key"}
    finally:
        s.openai_api_key = old
        update_key(os_client)


def test_switching_the_alias_changes_what_is_searched(os_client):
    s, first = settings(), settings().filings_index
    try:
        s.filings_index = f"{first}-next"
        ensure_index(os_client, ensure_model(os_client))
        assert search(os_client, "ransomware")  # a new index is not searched until the switch
        switch_alias(os_client)
        assert search(os_client, "ransomware") == []
    finally:
        s.filings_index = first
        switch_alias(os_client)
    assert search(os_client, "ransomware")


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
    agent = AnalystAgent(llm=ScriptedLLM(), os_client=os_client)
    out = agent.ask("Does Contoso disclose sanctions risk?", analyst_id="t1")
    assert out["answer"] == "Contoso discloses OFAC sanctions risk [S1] and cites a made-up filing ."
    assert out["sources"][0]["item"] == "1A" and out["sources"][0]["url"].startswith("https://www.sec.gov/")
    assert out["sources"][0]["text"] in {d["text"] for d in DOCS} and out["sources"][0]["fingerprint"]
    assert any("S7" in w for w in out["warnings"])
