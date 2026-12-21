import datetime as dt
from pathlib import Path

from analyst.chunking import chunk_text
from analyst.edgar import Filing, pick_filings
from analyst.evidence import compose
from analyst.ingest import filing_docs
from analyst.items import html_to_text, split_items

HTML = (Path(__file__).parent / "fixtures" / "tenk_sample.html").read_text()


def test_split_skips_table_of_contents_and_keeps_bodies():
    sections = {s.item: s for s in split_items(html_to_text(HTML), "10-K")}
    assert set(sections) == {"1", "1A", "1C", "7", "8"}
    assert "OFAC" in sections["1A"].text and "Taiwan" in sections["1A"].text
    assert sections["1A"].title == "Risk Factors"
    assert "hidden xbrl" not in html_to_text(HTML)


def test_eightk_items_and_titles():
    text = ("Item 2.02 Results of Operations and Financial Condition\n\n" + "Revenue rose. " * 30 +
            "\n\nItem 9.01 Financial Statements and Exhibits\n\n" + "Exhibit 99.1 press release. " * 10)
    sections = split_items(text, "8-K")
    assert [s.item for s in sections] == ["2.02", "9.01"]
    assert sections[0].title.startswith("Results of Operations")


def test_chunks_respect_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 150 for i in range(20))
    chunks = chunk_text(text, max_chars=2000, overlap_chars=200)
    assert len(chunks) > 5
    assert all(len(c) <= 2000 + 200 for c in chunks)
    assert chunks[1].split()[0] != "Paragraph"  # starts with overlap from the previous chunk


def test_filing_docs_filters_items_and_builds_citable_metadata():
    filing = Filing(cik=123, ticker="CTSO", company="Contoso Holdings", form="10-K", accession="0000000123-25-000001",
                    filing_date="2025-08-01", report_date="2025-06-30", primary_document="ctso-10k.htm")
    docs = filing_docs(filing, HTML, {"1", "1A", "1C", "7"})
    assert {d["item"] for d in docs} == {"1", "1A", "1C", "7"}
    assert docs[0]["url"] == "https://www.sec.gov/Archives/edgar/data/123/000000012325000001/ctso-10k.htm"
    assert all(d["sensitivity"] == "public" for d in docs)


def test_pick_latest_10k_and_recent_8ks():
    def f(form, date):
        return Filing(1, "X", "X", form, f"acc-{date}", date, "", "doc.htm")
    filings = [f("8-K", "2026-11-01"), f("10-K", "2026-02-01"), f("8-K", "2025-06-01"), f("10-K", "2025-02-01")]
    chosen = pick_filings(filings, eightk_days=365, eightk_max=10, today=dt.date(2026, 12, 1))
    assert [(c.form, c.filing_date) for c in chosen] == [("10-K", "2026-02-01"), ("8-K", "2026-11-01")]


def test_evidence_keeps_known_citations_only():
    sources = {"S1": {"id": "S1"}, "S2": {"id": "S2"}}
    out = compose("Sanctions risk is disclosed [S2, S9]. Chips come from Taiwan [S1].", sources)
    assert out["answer"] == "Sanctions risk is disclosed [S2]. Chips come from Taiwan [S1]."
    assert [s["id"] for s in out["sources"]] == ["S2", "S1"]
    assert "S9" in out["warnings"][0]
    assert compose("No idea.", sources)["warnings"] == ["The answer cites no sources; treat it as unsupported."]


def test_repeated_page_headers_continue_one_section():
    """Microsoft repeats 'PART I / Item 1A' at the top of every page; the section must span all pages."""
    html = (Path(__file__).parent / "fixtures" / "repeated_headers_10k.html").read_text()
    sections = {s.item: s for s in split_items(html_to_text(html), "10-K")}
    assert {"1A", "1B", "7", "7A"} <= set(sections)
    assert all(f"Risk page {i}:" in sections["1A"].text for i in range(6))
    assert all(f"MD&A page {i}:" in sections["7"].text for i in range(4))
    assert "Revenue increased" not in sections["1A"].text


def test_unicode_spaces_in_item_headings():
    html = (Path(__file__).parent / "fixtures" / "thin_space_8k.html").read_text()
    sections = split_items(html_to_text(html), "8-K")
    assert [s.item for s in sections] == ["5.07", "9.01"]
    assert sections[0].title.startswith("Submission of Matters")


def test_evidence_expands_citation_ranges():
    sources = {f"S{i}": {"id": f"S{i}"} for i in range(1, 13)}
    out = compose("Both depend on scarce chips [S10\u2013S12, S1-S2; S6].", sources)
    assert out["answer"] == "Both depend on scarce chips [S10, S11, S12, S1, S2, S6]."
    assert [s["id"] for s in out["sources"]] == ["S10", "S11", "S12", "S1", "S2", "S6"]


def test_page_footers_with_pipes_are_removed():
    html = "<p>Item 1A. Risk Factors</p><p>" + "Risk text. " * 30 + "</p><p>15 | PART I | Item 1A</p><p>More risk.</p>"
    text = html_to_text(html)
    assert "PART I | Item 1A" not in text and "More risk." in text
    assert "Item 1A. Risk Factors" in text
