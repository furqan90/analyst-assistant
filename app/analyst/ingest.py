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
from .items import html_to_text, split_items
from .store import bulk_index, client, ensure_index

log = logging.getLogger("analyst.ingest")


def read_seed(path: str) -> list[str]:
    with open(path, newline="") as f:
        return [row["ticker"].strip().upper() for row in csv.DictReader(f) if row.get("ticker", "").strip()]


def filing_docs(filing: Filing, html: str, tenk_items: set[str]) -> list[dict]:
    """One OpenSearch document per chunk, without embeddings yet."""
    sections = split_items(html_to_text(html), filing.form)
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
                "url": filing.url,
                "text": chunk,
            })
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="*", help="only these tickers (default: the seed file)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    s = settings()
    tickers = args.tickers or read_seed(s.seed_file)
    edgar = EdgarClient(s.sec_user_agent, s.cache_dir)
    embedder = get_embedder()
    os_client = client()
    ensure_index(os_client, embedder.dims)
    tenk_items = {i.strip().upper() for i in s.tenk_items.split(",")}

    known = edgar.ticker_map()
    total, failed = 0, []
    for ticker in tickers:
        if ticker not in known:
            log.warning("%s: not in EDGAR's ticker list, skipped", ticker)
            failed.append(ticker)
            continue
        cik, _ = known[ticker]
        try:
            chosen = pick_filings(edgar.filings(cik, ticker, {"10-K", "8-K"}), s.eightk_days, s.eightk_max)
            for filing in chosen:
                docs = filing_docs(filing, edgar.document(filing), tenk_items)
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
