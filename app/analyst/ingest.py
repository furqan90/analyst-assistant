"""Load the seed companies' filings from EDGAR into OpenSearch.

    python -m analyst.ingest                 # every company in the seed file
    python -m analyst.ingest --tickers MSFT AAPL
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys

from .chunking import chunk_text
from .config import settings
from .edgar import EdgarClient, Filing, pick_filings
from .embeddings import get_embedder
from .items import (html_to_text, merge_sections, needs_exhibit_13, split_by_titles, split_items, split_tenk,
                    stub_items)
from .store import bulk_index, client, ensure_index

log = logging.getLogger("analyst.ingest")


def read_seed(path: str) -> dict[str, int | None]:
    """Ticker -> CIK override (None = look it up in EDGAR's ticker list)."""
    with open(path, newline="") as f:
        return {row["ticker"].strip().upper(): (int(row["cik"]) if (row.get("cik") or "").strip() else None)
                for row in csv.DictReader(f) if (row.get("ticker") or "").strip()}


def filing_sections(edgar: EdgarClient, filing: Filing, html: str) -> list:
    """Split a filing into Items. For a 10-K laid out as an annual report, fall back to section titles; if it
    incorporates Item 1A / 7 by reference, read them from the Annual Report exhibit (EX-13)."""
    text = html_to_text(html)
    if filing.form != "10-K":
        return split_items(text, filing.form)
    sections = split_tenk(text)
    stubs = stub_items(sections)
    if not stubs:
        return sections
    # 1. A stub Item may point to a section elsewhere in the same document ("...in the Financial Section of this
    #    report"): look for the standard titles, and any title the stub quotes.
    extra = [(item, title) for item, title in stubs.items() if title]
    same_doc = [s for s in split_by_titles(text, extra) if s.item in stubs]
    sections = merge_sections(sections, same_doc)
    # 2. Still missing, or pointing to the Annual Report: read the Annual Report exhibit (EX-13).
    if needs_exhibit_13(sections):
        found = edgar.exhibit(filing, "EX-13")
        if found:
            url, ex_html = found
            ex_sections = split_by_titles(html_to_text(ex_html), extra)
            for sec in ex_sections:
                sec.url = url
            log.info("%s %s: using Annual Report exhibit for %s", filing.ticker, filing.accession,
                     [s.item for s in ex_sections])
            sections = merge_sections(sections, ex_sections)
    return sections


def filing_docs(filing: Filing, html: str | None, tenk_items: set[str], sections: list | None = None) -> list[dict]:
    """One OpenSearch document per chunk, without embeddings yet."""
    if sections is None:
        sections = split_tenk(html_to_text(html)) if filing.form == "10-K" else split_items(html_to_text(html), filing.form)
    if filing.form == "10-K":
        sections = [s for s in sections if s.item in tenk_items]
    docs = []
    for section in sections:
        for n, chunk in enumerate(chunk_text(section.text)):
            docs.append({
                "chunk_id": f"{filing.accession}:{section.item}:{n}",
                "doc_type": "filing",
                "sensitivity": "public",
                "cik": str(filing.cik),
                "ticker": filing.ticker,
                "company": filing.company,
                "form": filing.form,
                "accession": filing.accession,
                "filing_date": filing.filing_date,
                "report_date": filing.report_date or None,
                "item": section.item,
                "item_title": section.title,
                "chunk_no": n,
                "url": section.url or filing.url,
                "text": chunk,
            })
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="*", help="only these tickers (default: the seed file)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    s = settings()
    seed = read_seed(s.seed_file)
    tickers = [t.upper() for t in args.tickers] if args.tickers else list(seed)
    edgar = EdgarClient(s.sec_user_agent, s.cache_dir)
    embedder = get_embedder()
    os_client = client()
    ensure_index(os_client, embedder.dims)
    tenk_items = {i.strip().upper() for i in s.tenk_items.split(",")}

    known = edgar.ticker_map()
    total, failed = 0, []
    for ticker in tickers:
        cik = seed.get(ticker) or (known[ticker][0] if ticker in known else None)
        if cik is None:
            log.warning("%s: not in EDGAR's ticker list and no CIK in the seed file, skipped", ticker)
            failed.append(ticker)
            continue
        try:
            chosen = pick_filings(edgar.filings(cik, ticker, {"10-K", "8-K"}), s.eightk_days, s.eightk_max)
            for filing in chosen:
                sections = filing_sections(edgar, filing, edgar.document(filing))
                docs = filing_docs(filing, None, tenk_items, sections)
                if not docs:
                    log.warning("%s %s %s: no Items found", ticker, filing.form, filing.accession)
                    continue
                for doc, vec in zip(docs, embedder.embed([d["text"] for d in docs])):
                    doc["embedding"] = vec
                total += bulk_index(os_client, docs)
                log.info("%s %s %s: %d chunks", ticker, filing.form, filing.filing_date, len(docs))
        except Exception:  # keep going: one bad filing shouldn't stop the run
            log.exception("%s: failed", ticker)
            failed.append(ticker)
    log.info("Done: %d chunks indexed; %d tickers failed %s", total, len(failed), failed or "")
    return 1 if failed and len(failed) == len(tickers) else 0


if __name__ == "__main__":
    sys.exit(main())
