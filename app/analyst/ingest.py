"""Load the seed companies' filings from EDGAR into OpenSearch.

    python -m analyst.ingest                 # every company in the seed file
    python -m analyst.ingest --tickers MSFT AAPL
    python -m analyst.ingest --update-key    # after changing OPENAI_API_KEY: give OpenSearch the new one
    python -m analyst.ingest --switch        # after a full load into a new FILINGS_INDEX: make the agent use it
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import sys

from .chunking import chunk_spans
from .config import settings
from .edgar import EdgarClient, Filing, pick_filings
from .items import (html_to_text, merge_sections, needs_exhibit_13, split_by_titles, split_items, split_tenk,
                    stub_items)
from .model import ensure_model, update_key
from .store import client, ensure_index, index_filing, switch_alias

log = logging.getLogger("analyst.ingest")


def read_seed(path: str) -> dict[str, int | None]:
    """Ticker -> CIK override (None = look it up in EDGAR's ticker list)."""
    with open(path, newline="") as f:
        return {row["ticker"].strip().upper(): (int(row["cik"]) if (row.get("cik") or "").strip() else None)
                for row in csv.DictReader(f) if (row.get("ticker") or "").strip()}


def sha256(document: str) -> str:
    return hashlib.sha256(document.encode("utf-8")).hexdigest()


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
                sec.url, sec.source_sha256 = url, sha256(ex_html)
            log.info("%s %s: using Annual Report exhibit for %s", filing.ticker, filing.accession,
                     [s.item for s in ex_sections])
            sections = merge_sections(sections, ex_sections)
    return sections


def filing_docs(filing: Filing, html: str | None, tenk_items: set[str], sections: list | None = None) -> list[dict]:
    """One OpenSearch document per chunk. OpenSearch adds the fingerprint and the embedding."""
    if sections is None:
        sections = split_tenk(html_to_text(html)) if filing.form == "10-K" else split_items(html_to_text(html), filing.form)
    if filing.form == "10-K":
        sections = [s for s in sections if s.item in tenk_items]
    source_sha256 = sha256(html) if html is not None else None
    docs = []
    for section in sections:
        for n, (start, end) in enumerate(chunk_spans(section.text)):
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
                "char_start": start,
                "char_end": end,
                "source_sha256": section.source_sha256 or source_sha256,
                "url": section.url or filing.url,
                "text": section.text[start:end],
            })
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="*", help="only these tickers (default: the seed file)")
    parser.add_argument("--switch", action="store_true", help="point the agent at FILINGS_INDEX and stop")
    parser.add_argument("--update-key", action="store_true", help="give OpenSearch the current OPENAI_API_KEY and stop")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    s = settings()
    os_client = client()
    if args.switch:
        switch_alias(os_client)
        log.info("%s now points at %s", s.filings_alias, s.filings_index)
        return 0
    if args.update_key:
        update_key(os_client)
        log.info("OpenSearch now uses the current OPENAI_API_KEY")
        return 0
    seed = read_seed(s.seed_file)
    tickers = [t.upper() for t in args.tickers] if args.tickers else list(seed)
    edgar = EdgarClient(s.sec_user_agent, s.cache_dir)
    ensure_index(os_client, ensure_model(os_client))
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
                html = edgar.document(filing)
                docs = filing_docs(filing, html, tenk_items, filing_sections(edgar, filing, html))
                if not docs:
                    log.warning("%s %s %s: no Items found", ticker, filing.form, filing.accession)
                    continue
                total += index_filing(os_client, docs)
                log.info("%s %s %s: %d chunks", ticker, filing.form, filing.filing_date, len(docs))
        except Exception:  # keep going: one bad filing shouldn't stop the run
            log.exception("%s: failed", ticker)
            failed.append(ticker)
    log.info("Done: %d chunks indexed; %d tickers failed %s", total, len(failed), failed or "")
    return 1 if failed and len(failed) == len(tickers) else 0


if __name__ == "__main__":
    sys.exit(main())
