import datetime as dt
from pathlib import Path

from analyst.chunking import chunk_spans, chunk_text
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


def test_chunk_spans_are_exact_and_cover_the_text():
    text = "Heading\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 150 for i in range(20)) + "\n\n" + "x" * 5000 + "\n\nEnd."
    spans = chunk_spans(text, max_chars=2000, overlap_chars=200)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(text[a:b] == text[a:b].strip() for a, b in spans)
    assert all(not text[end:start].strip() for (_, end), (start, _) in zip(spans, spans[1:]))  # no text lost
    assert chunk_spans("  \n\n ") == []


def test_table_cells_do_not_run_together():
    bare = "<table><tr><td>Revenue</td><td>$245,122</td><td>211,915</td></tr></table>"
    assert html_to_text(bare).split() == ["Revenue", "$245,122", "211,915"]
    wrapped = "<table><tr><td><div>Revenue</div></td><td><div>$245,122</div></td></tr></table>"
    assert html_to_text(wrapped) == "Revenue\n$245,122"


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


FIX = Path(__file__).parent / "fixtures"


def test_annual_report_layout_falls_back_to_section_titles():
    """GE / Honeywell / McDonald's: titled sections, Item numbers only in a cross-reference index at the end."""
    from analyst.items import split_tenk

    sections = {s.item: s for s in split_tenk(html_to_text((FIX / "annual_report_layout_10k.html").read_text()))}
    assert all(f"Risk paragraph {i}:" in sections["1A"].text for i in range(8))
    assert "Continued risk text after a running page header" in sections["1A"].text
    assert "LEGAL PROCEEDINGS" not in sections["1A"].text
    assert "MD&A paragraph 5" in sections["7"].text and "Risk paragraph" not in sections["7"].text
    assert "shareholder suits" in sections["3"].text
    assert sections["1A"].title == "Risk Factors"


def test_incorporated_by_reference_reads_exhibit_13():
    from analyst.edgar import Filing, find_exhibit_url
    from analyst.ingest import filing_sections

    url = find_exhibit_url((FIX / "filing_index.html").read_text(), "EX-13")
    assert url == "https://www.sec.gov/Archives/edgar/data/72971/000007297126000010/wfc-1231x2025xex13.htm"

    class FakeEdgar:
        def exhibit(self, filing, doc_type):
            assert doc_type == "EX-13"
            return url, (FIX / "annual_report_ex13.html").read_text()

    filing = Filing(72971, "WFC", "Wells Fargo", "10-K", "0000072971-26-000010", "2026-02-20", "2025-12-31",
                    "wfc-20251231.htm")
    sections = {s.item: s for s in filing_sections(FakeEdgar(), filing, (FIX / "incorporated_by_reference_10k.html").read_text())}
    assert "Risk paragraph 7:" in sections["1A"].text and sections["1A"].url == url
    docs = filing_docs(filing, None, {"1A", "7"}, list(sections.values()))
    assert {d["url"] for d in docs if d["item"] == "1A"} == {url}


def test_well_split_10k_does_not_fetch_exhibits():
    from analyst.ingest import filing_sections

    class NoEdgar:
        def exhibit(self, *a):
            raise AssertionError("should not fetch EX-13")

    filing = Filing(123, "CTSO", "Contoso", "10-K", "0000000123-25-000001", "2025-08-01", "", "c.htm")
    html = "<p>Item 1A. Risk Factors</p><p>" + "Real risk text. " * 200 + "</p><p>Item 2. Properties</p><p>" + "x " * 150 + "</p>"
    assert [s.item for s in filing_sections(NoEdgar(), filing, html)][0] == "1A"


def test_seed_cik_override(tmp_path):
    from analyst.ingest import read_seed

    p = tmp_path / "seed.csv"
    p.write_text("ticker,sector,cik\nXOM,Energy,34088\nMSFT,Technology,\n")
    assert read_seed(str(p)) == {"XOM": 34088, "MSFT": None}


def test_runin_upper_case_headings():
    """GE: 'RISK FACTORS. The following discussion...' starts a section mid-line; footers '2025 FORM 10-K 23'."""
    from analyst.items import split_tenk

    text = html_to_text((FIX / "runin_headings_10k.html").read_text())
    assert "FORM 10-K 23" not in text
    sections = {s.item: s for s in split_tenk(text)}
    assert all(f"Risk paragraph {i}:" in sections["1A"].text for i in range(8))
    assert "continued after footer" in sections["1A"].text
    assert "Risk paragraph" not in sections["1C"].text
    assert "MD&A paragraph 5" in sections["7"].text
    assert "Note 23" in sections["3"].text and "sentence case" in sections["3"].text


def _p(*paras):
    return "".join(f"<p>{x}</p>" for x in paras)


def test_annual_report_titles_stop_at_sustainability_and_risk_management():
    from analyst.items import split_by_titles
    text = html_to_text(_p("RISK FACTORS", "Citi risk text. " * 300, "SUSTAINABILITY", "Climate text. " * 300,
                           "HUMAN CAPITAL RESOURCES AND MANAGEMENT", "People text. " * 300,
                           "MANAGING GLOBAL RISK", "Risk management text. " * 300))
    risk = {s.item: s for s in split_by_titles(text)}["1A"].text
    assert "Citi risk text." in risk and "Climate text." not in risk and "Risk management text." not in risk


def test_item_numbers_not_in_10k_are_ignored():
    from analyst.items import split_tenk
    text = html_to_text(_p("Item 1A. Risk Factors", "Risk text. " * 300, "Item 60 of the cross reference", "y " * 2000,
                           "Item 2. Properties", "z " * 100))
    items = [s.item for s in split_tenk(text)]
    assert "60" not in items and "1A" in items


XOM_STUB = ("Reference is made to the section entitled \u201cManagement\u2019s Discussion and Analysis of Financial "
            "Condition and Results of Operations\u201d in the Financial Section of this report.")


def test_stub_item_7_found_in_same_document():
    from analyst.ingest import filing_sections

    class NoEdgar:
        def exhibit(self, *a):
            raise AssertionError("should not fetch EX-13")

    filing = Filing(34088, "XOM", "Exxon Mobil", "10-K", "0000034088-26-000001", "2026-02-20", "", "xom.htm")
    html = _p("Item 1A. Risk Factors", "Oil risk. " * 300, "Item 7. Management\u2019s Discussion and Analysis", XOM_STUB,
              "Item 8. Financial Statements", "See Financial Section.", "Item 16. Form 10-K Summary", "None.",
              "FINANCIAL SECTION", "MANAGEMENT\u2019S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS",
              "Upstream earnings rose. " * 300, "Report of Independent Registered Public Accounting Firm", "Audit text. " * 200)
    md_a = {s.item: s for s in filing_sections(NoEdgar(), filing, html)}["7"].text
    assert "Upstream earnings rose." in md_a and "Audit text." not in md_a


def _ex13_case(stub, ex13_heading):
    from analyst.ingest import filing_sections
    url = "https://www.sec.gov/Archives/edgar/data/1/x/ex13.htm"
    calls = []

    class FakeEdgar:
        def exhibit(self, filing, doc_type):
            calls.append(doc_type)
            return url, _p(ex13_heading, "Revenue grew. " * 300, "Report of Independent Registered Public Accounting Firm",
                           "Audit text. " * 200)

    filing = Filing(1, "TST", "Test", "10-K", "0000000001-26-000001", "2026-02-20", "", "t.htm")
    html = _p("Item 1A. Risk Factors", "Real risk. " * 300, "Item 7. Management\u2019s Discussion and Analysis", stub,
              "Item 8. Financial Statements", "See annual report.")
    sections = {s.item: s for s in filing_sections(FakeEdgar(), filing, html)}
    return calls, sections, url


def test_item_7_stub_fetches_ex13_even_when_1a_is_fine():
    calls, sections, url = _ex13_case(
        "Refer to pages 6 through 38 of IBM\u2019s 2025 Annual Report to Stockholders, which are incorporated herein by reference.",
        "Management Discussion")
    assert calls == ["EX-13"]
    assert "Revenue grew." in sections["7"].text and sections["7"].url == url
    assert "Audit text." not in sections["7"].text and "Real risk." in sections["1A"].text


def test_item_7_stub_quoted_title_used_in_ex13():
    calls, sections, url = _ex13_case(
        "The information required is incorporated by reference from \u201cFinancial Review\u201d in the 2025 Annual Report to Shareholders.",
        "Financial Review")
    assert "Revenue grew." in sections["7"].text and sections["7"].url == url


def test_wrapped_title_heading_is_found():
    from analyst.items import split_by_titles
    text = ("CONTENTS\nMANAGEMENT\u2019S DISCUSSION AND ANALYSIS \nOF FINANCIAL CONDITION AND RESULTS OF OPERATIONS8\n"
            "RISK FACTORS49\nSUSTAINABILITY62\n\n"
            "MANAGEMENT\u2019S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION \nAND RESULTS OF OPERATIONS\n\n"
            "EXECUTIVE SUMMARY\n\n" + "Citi demonstrated progress. " * 300 + "\n\nRISK FACTORS\n\n" + "Risk. " * 400
            + "\n\nSUSTAINABILITY\n\n" + "Climate. " * 300)
    secs = {s.item: s for s in split_by_titles(text)}
    assert "Citi demonstrated progress." in secs["7"].text and "Risk. " not in secs["7"].text
    assert "Climate." not in secs["1A"].text


def test_subsection_titles_between_running_headers_do_not_end_section():
    from analyst.items import split_by_titles
    page = "Management Discussion\n\n" + "Revenue detail. " * 250 + "\n\n"
    text = (page * 3 + "Human Capital\n\nPeople text.\n\n" + page + "OTHER INFORMATION\n\nLooking Forward text.\n\n" + page * 2
            + "Report of Independent Registered Public Accounting Firm\n\n" + "Audit text. " * 300)
    secs = {s.item: s for s in split_by_titles(text)}
    md_a = secs["7"].text
    assert "People text." in md_a and "Looking Forward text." in md_a and "Audit text." not in md_a
    assert "9B" not in secs


def test_page_headers_with_a_contents_link_are_titles():
    """Chevron: Item 7 only points to the 'Financial Table of Contents', and each MD&A page header reads
    'Management's Discussion and Analysis ... Financial Table of Contents' on one line."""
    from analyst.ingest import filing_sections

    class NoEdgar:
        def exhibit(self, *a):
            raise AssertionError("should not fetch EX-13")

    filing = Filing(93410, "CVX", "Chevron", "10-K", "0000093410-26-000078", "2026-02-24", "", "cvx.htm")
    html = (FIX / "title_with_contents_link_10k.html").read_text()
    md_a = {s.item: s for s in filing_sections(NoEdgar(), filing, html)}["7"].text
    assert all(f"MD&A page {i}:" in md_a for i in range(5))
    assert "Quarterly Results" in md_a
    assert "Management is responsible" not in md_a and "We audited" not in md_a
