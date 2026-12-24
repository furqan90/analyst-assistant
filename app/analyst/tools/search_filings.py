"""search_filings: hybrid search over filing passages. Each passage gets a source id (S1, S2...)
that the answer must cite."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..store import SearchFilters, hybrid_search


@dataclass
class SourceRegistry:
    """The sources found during one turn, numbered in the order they were first seen."""
    by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    _by_chunk: dict[str, str] = field(default_factory=dict)

    def add(self, hit: dict[str, Any]) -> str:
        if hit["chunk_id"] in self._by_chunk:
            return self._by_chunk[hit["chunk_id"]]
        sid = f"S{len(self.by_id) + 1}"
        self._by_chunk[hit["chunk_id"]] = sid
        self.by_id[sid] = {
            "id": sid,
            "chunk_id": hit["chunk_id"],
            "company": hit.get("company"),
            "ticker": hit.get("ticker"),
            "form": hit.get("form"),
            "filing_date": hit.get("filing_date"),
            "item": hit.get("item"),
            "item_title": hit.get("item_title"),
            "accession": hit.get("accession"),
            "url": hit.get("url"),
            # Provenance: the exact passage, where it sits, and fingerprints to check it against later
            "chunk_no": hit.get("chunk_no"),
            "char_start": hit.get("char_start"),
            "char_end": hit.get("char_end"),
            "text": hit.get("text"),
            "fingerprint": hit.get("fingerprint"),
            "source_sha256": hit.get("source_sha256"),
        }
        return sid


class SearchFilingsArgs(BaseModel):
    query: str = Field(description="What to look for, in plain words, e.g. 'supply chain concentration in China'")
    tickers: list[str] = Field(default_factory=list, description="Limit to these tickers, e.g. ['MSFT']. Empty = all.")
    forms: list[str] = Field(default_factory=list, description="Limit to forms: '10-K', '8-K'. Empty = all.")
    items: list[str] = Field(default_factory=list,
                             description="Limit to Items, e.g. ['1A'] risk factors, ['1C'] cybersecurity, "
                                         "['7'] MD&A, ['3'] legal proceedings, ['2.02'] 8-K results. Empty = all.")
    date_from: str | None = Field(default=None, description="Earliest filing date, YYYY-MM-DD")
    date_to: str | None = Field(default=None, description="Latest filing date, YYYY-MM-DD")


def format_passages(hits: list[dict[str, Any]], registry: SourceRegistry) -> str:
    if not hits:
        return "No matching passages."
    blocks = []
    for hit in hits:
        sid = registry.add(hit)
        item = f"Item {hit.get('item')}" + (f" ({hit['item_title']})" if hit.get("item_title") else "")
        blocks.append(f"[{sid}] {hit.get('company')} ({hit.get('ticker')}), {hit.get('form')} filed "
                      f"{hit.get('filing_date')}, {item}\n{hit['text']}")
    return "\n\n---\n\n".join(blocks)


def make_search_filings(os_client, registry: SourceRegistry, sensitivity: list[str], k: int = 8) -> StructuredTool:
    def search_filings(query: str, tickers: list[str] | None = None, forms: list[str] | None = None,
                       items: list[str] | None = None, date_from: str | None = None,
                       date_to: str | None = None) -> str:
        filters = SearchFilters(tickers=tickers or [], forms=forms or [], items=items or [],
                                date_from=date_from, date_to=date_to, sensitivity=sensitivity)
        return format_passages(hybrid_search(os_client, query, filters, k), registry)

    return StructuredTool.from_function(
        func=search_filings,
        name="search_filings",
        description="Search SEC filing passages (10-K Items and 8-Ks) by keyword and meaning. Returns passages "
                    "tagged [S1], [S2]... Cite those ids for every claim you take from them.",
        args_schema=SearchFilingsArgs,
    )
