"""OpenSearch: the filings index, its pipelines, bulk loading and hybrid search.

OpenSearch fingerprints and embeds each chunk as it is indexed, and embeds each question as it is searched.
Design: docs/ingestion-pipeline-d2.md"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from opensearchpy import OpenSearch, helpers

from .config import settings


def client() -> OpenSearch:
    s = settings()
    return OpenSearch(hosts=[s.opensearch_url], http_auth=(s.opensearch_user, s.opensearch_password),
                      verify_certs=s.opensearch_verify_certs, ssl_show_warn=False, timeout=60)


def index_body(model_id: str) -> dict[str, Any]:
    keyword = {"type": "keyword"}
    return {
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0,
                               "default_pipeline": settings().ingest_pipeline}},
        "mappings": {
            "properties": {
                "chunk_id": keyword,
                "doc_type": keyword,      # filing (later: note)
                "sensitivity": keyword,   # public | internal | restricted (enforced in step 5)
                "cik": keyword,
                "lei": keyword,           # filled in step 2 by the CIK-to-LEI crosswalk
                "ticker": keyword,
                "company": {"type": "text", "fields": {"raw": keyword}},
                "form": keyword,
                "accession": keyword,
                "filing_date": {"type": "date"},
                "report_date": {"type": "date"},
                "item": keyword,
                "item_title": {"type": "text"},
                "chunk_no": {"type": "integer"},
                "url": {"type": "keyword", "index": False},
                "char_start": {"type": "integer"},  # position in the Item's cleaned text
                "char_end": {"type": "integer"},
                "source_sha256": keyword,  # of the EDGAR document the chunk came from
                "fingerprint": keyword,    # of the chunk's text, added by the ingest pipeline
                # Keyword index (BM25) on the text, plus a vector in text_semantic_info.embedding
                "text": {"type": "semantic", "model_id": model_id, "analyzer": "english",
                         "skip_existing_embedding": True},
            }
        },
    }


FINGERPRINT = {
    "description": "SHA-256 of each chunk's text",
    "processors": [{"fingerprint": {"fields": ["text"], "target_field": "fingerprint",
                                    "hash_method": "SHA-256@2.16.0"}}],
}


def ranking_pipelines(weights: tuple[float, float]) -> dict[str, dict[str, Any]]:
    """Two ways to combine the keyword and vector results of a hybrid query."""
    return {
        "blend": {"phase_results_processors": [{"normalization-processor": {
            "normalization": {"technique": "min_max"},
            "combination": {"technique": "arithmetic_mean", "parameters": {"weights": list(weights)}}}}]},
        "rrf": {"phase_results_processors": [{"score-ranker-processor": {"combination": {"technique": "rrf"}}}]},
    }


def ensure_index(c: OpenSearch, model_id: str) -> None:
    """Create the pipelines and the index. The first index also gets the alias that the agent searches."""
    s = settings()
    c.ingest.put_pipeline(id=s.ingest_pipeline, body=FINGERPRINT)
    for name, body in ranking_pipelines(s.hybrid_weights).items():
        c.transport.perform_request("PUT", f"/_search/pipeline/{s.search_pipeline}-{name}", body=body)
    if not c.indices.exists(index=s.filings_index):
        c.indices.create(index=s.filings_index, body=index_body(model_id))
    if not c.indices.exists_alias(name=s.filings_alias):
        switch_alias(c)


def switch_alias(c: OpenSearch) -> None:
    """Point the agent's alias at the index that ingestion writes to, in one step."""
    s = settings()
    old = list(c.indices.get_alias(name=s.filings_alias)) if c.indices.exists_alias(name=s.filings_alias) else []
    c.indices.update_aliases(body={"actions": [
        *({"remove": {"index": index, "alias": s.filings_alias}} for index in old),
        {"add": {"index": s.filings_index, "alias": s.filings_alias}}]})


def index_filing(c: OpenSearch, docs: list[dict[str, Any]]) -> int:
    """Load all of one filing's chunks, then delete chunks left over from an earlier load of the same filing."""
    index = settings().filings_index
    actions = ({"_index": index, "_id": d["chunk_id"], "_source": d} for d in docs)
    ok, _ = helpers.bulk(c, actions, chunk_size=100, request_timeout=300, refresh=True)
    c.delete_by_query(index=index, refresh=True, body={"query": {"bool": {
        "filter": [{"terms": {"accession": sorted({d["accession"] for d in docs})}}],
        "must_not": [{"terms": {"chunk_id": [d["chunk_id"] for d in docs]}}]}}})
    return ok


@dataclass
class SearchFilters:
    tickers: list[str] = field(default_factory=list)
    forms: list[str] = field(default_factory=list)
    items: list[str] = field(default_factory=list)
    date_from: str | None = None
    date_to: str | None = None
    sensitivity: list[str] = field(default_factory=lambda: ["public"])

    def clauses(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"terms": {"sensitivity": self.sensitivity}}]
        if self.tickers:
            out.append({"terms": {"ticker": [t.upper() for t in self.tickers]}})
        if self.forms:
            out.append({"terms": {"form": self.forms}})
        if self.items:
            out.append({"terms": {"item": [i.upper() for i in self.items]}})
        if self.date_from or self.date_to:
            rng = {k: v for k, v in (("gte", self.date_from), ("lte", self.date_to)) if v}
            out.append({"range": {"filing_date": rng}})
        return out


def hybrid_query(text: str, filters: SearchFilters, k: int) -> dict[str, Any]:
    depth = max(k * 5, 50)
    return {
        "size": k,
        "_source": {"excludes": ["text_semantic_info"]},
        "query": {"hybrid": {
            "queries": [
                {"multi_match": {"query": text, "fields": ["text", "item_title^2", "company"]}},
                {"neural": {"text": {"query_text": text, "k": depth}}},
            ],
            "filter": {"bool": {"filter": filters.clauses()}},  # applied inside both searches, before ranking
        }},
    }


def hybrid_search(c: OpenSearch, text: str, filters: SearchFilters, k: int | None = None,
                  ranking: str | None = None) -> list[dict[str, Any]]:
    s = settings()
    resp = c.search(index=s.filings_alias, body=hybrid_query(text, filters, k or s.top_k),
                    params={"search_pipeline": f"{s.search_pipeline}-{ranking or s.ranking}"})
    return [{**hit["_source"], "score": hit["_score"]} for hit in resp["hits"]["hits"]]
