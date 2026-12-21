"""SEC EDGAR client: company lookup, filing lists and documents, with a disk cache.

The SEC allows about 10 requests a second and asks for a User-Agent naming you and an email:
https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{accession}-index.htm"


@dataclass(frozen=True)
class Filing:
    cik: int
    ticker: str
    company: str
    form: str
    accession: str  # with dashes, e.g. 0000320193-24-000123
    filing_date: str  # YYYY-MM-DD
    report_date: str
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(cik=self.cik, acc=self.accession.replace("-", ""), doc=self.primary_document)


class EdgarClient:
    def __init__(self, user_agent: str, cache_dir: str | Path, min_interval: float = 0.12):
        if not user_agent or "@" not in user_agent:
            raise ValueError("SEC_USER_AGENT must name you and give an email, e.g. 'Jane Doe jane@example.com'")
        self.http = httpx.Client(headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
                                 timeout=60, follow_redirects=True)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self._last = 0.0

    def _get(self, url: str, max_age_days: float | None = None) -> bytes:
        path = self.cache / hashlib.sha256(url.encode()).hexdigest()
        if path.exists() and (max_age_days is None or time.time() - path.stat().st_mtime < max_age_days * 86400):
            return path.read_bytes()
        for attempt in range(5):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            resp = self.http.get(url)
            if resp.status_code in (429, 503):
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            path.write_bytes(resp.content)
            return resp.content
        resp.raise_for_status()
        raise RuntimeError(f"EDGAR kept refusing {url}")

    def ticker_map(self) -> dict[str, tuple[int, str]]:
        data = json.loads(self._get(TICKERS_URL, max_age_days=7))
        return {row["ticker"].upper(): (int(row["cik_str"]), row["title"]) for row in data.values()}

    def filings(self, cik: int, ticker: str, forms: set[str]) -> list[Filing]:
        sub = json.loads(self._get(SUBMISSIONS_URL.format(cik=cik), max_age_days=1))
        recent = sub["filings"]["recent"]
        out = []
        for i, form in enumerate(recent["form"]):
            if form in forms and recent["primaryDocument"][i]:
                out.append(Filing(cik=cik, ticker=ticker, company=sub["name"], form=form,
                                  accession=recent["accessionNumber"][i], filing_date=recent["filingDate"][i],
                                  report_date=recent["reportDate"][i], primary_document=recent["primaryDocument"][i]))
        return out  # newest first, as EDGAR lists them

    def document(self, filing: Filing) -> str:
        return self._get(filing.url).decode("utf-8", errors="replace")

    def exhibit(self, filing: Filing, doc_type: str = "EX-13") -> tuple[str, str] | None:
        """(url, html) of the filing's first exhibit of this type, e.g. the Annual Report (EX-13), or None."""
        acc = filing.accession.replace("-", "")
        index_html = self._get(INDEX_URL.format(cik=filing.cik, acc=acc, accession=filing.accession))
        url = find_exhibit_url(index_html.decode("utf-8", errors="replace"), doc_type)
        return (url, self._get(url).decode("utf-8", errors="replace")) if url else None


def find_exhibit_url(index_html: str, doc_type: str) -> str | None:
    """Read a filing's -index.htm 'Document Format Files' table and return the first document of `doc_type`."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(index_html, "lxml")
    for row in soup.select("table.tableFile tr"):
        cells = row.find_all("td")
        if len(cells) < 4:
            continue
        link = cells[2].find("a")
        if link and cells[3].get_text(strip=True).upper().startswith(doc_type.upper()):
            href = link.get("href", "").replace("/ix?doc=", "")
            if href.lower().endswith((".htm", ".html", ".txt")):
                return "https://www.sec.gov" + href if href.startswith("/") else href
    return None


def pick_filings(filings: list[Filing], eightk_days: int, eightk_max: int, today: dt.date | None = None) -> list[Filing]:
    """The latest 10-K, plus 8-Ks from the last `eightk_days` days (at most `eightk_max`)."""
    today = today or dt.date.today()
    tenk = next((f for f in filings if f.form == "10-K"), None)
    cutoff = (today - dt.timedelta(days=eightk_days)).isoformat()
    eightks = [f for f in filings if f.form == "8-K" and f.filing_date >= cutoff][:eightk_max]
    return ([tenk] if tenk else []) + eightks
