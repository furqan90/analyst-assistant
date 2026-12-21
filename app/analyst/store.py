"""OpenSearch: the filings index, the hybrid search pipeline, bulk loading and hybrid search."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from opensearchpy import OpenSearch, helpers

from .config import settings


def client() -> OpenSearch:
    s = settings()
    return OpenSearch(hosts=[s.opensearch_url], http_auth=(s.opensearch_user, s.opensearch_password),
                      verify_certs=s.opensearch_verify_certs, ssl_show_warn=False, timeout=60)


def index_body(dims: int) -> dict[str, Any]:
    keyword = {"type": "keyword"}
    return {
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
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
                "text": {"type": "text", "analyzer": "english"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dims,
                    "method": {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"},
                },
            }
        },
    }


def pipeline_body(weights: tuple[float, float]) -> dict[str, Any]:
    return {
        "description": "Hybrid search for filings: keyword and vector scores, min-max normalised, weighted mean",
        "phase_results_processors": [{
            "normalization-processor": {
                "normalization": {"technique": "min_max"},
                "combination": {"technique": "arithmetic_mean", "parameters": {"weights": list(weights)}},
            }
        }],
    }


def ensure_index(os_client: OpenSearch, dims: int) -> None:
    s = settings()
    os_client.transport.perform_request("PUT", f"/_search/pipeline/{s.search_pipeline}",
                                        body=pipeline_body(s.hybrid_weights))
    if not os_client.indices.exists(index=s.filings_index):
        os_client.indices.create(index=s.filings_index, body=index_body(dims))


def bulk_index(os_client: OpenSearch, docs: Iterable[dict[str, Any]]) -> int:
    index = settings().filings_index
    actions = ({"_index": index, "_id": d["chunk_id"], "_source": d} for d in docs)
    ok, _ = helpers.bulk(os_client, actions, chunk_size=200, request_timeout=120)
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


def hybrid_query(text: str, vector: list[float], filters: SearchFilters, k: int) -> dict[str, Any]:
    clauses = filters.clauses()
    return {
        "size": k,
        "_source": {"excludes": ["embedding"]},
        "query": {
            "hybrid": {
                "queries": [
                    {"bool": {"must": [{"multi_match": {"query": text, "fields": ["text", "item_title^2", "company"]}}],
                              "filter": clauses}},
                    {"knn": {"embedding": {"vector": vector, "k": max(k * 5, 50),
                                           "filter": {"bool": {"filter": clauses}}}}},
                ]
            }
        },
    }


def hybrid_search(os_client: OpenSearch, text: str, vector: list[float], filters: SearchFilters,
                  k: int | None = None) -> list[dict[str, Any]]:
    s = settings()
    body = hybrid_query(text, vector, filters, k or s.top_k)
    resp = os_client.search(index=s.filings_index, body=body, params={"search_pipeline": s.search_pipeline})
    return [{**hit["_source"], "score": hit["_score"]} for hit in resp["hits"]["hits"]]
