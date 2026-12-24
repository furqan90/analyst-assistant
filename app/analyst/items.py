"""Turn a filing's HTML into text and split it into Items (10-K: Item 1A, Item 7; 8-K: Item 2.02...)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

TENK_TITLES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments", "1C": "Cybersecurity",
    "2": "Properties", "3": "Legal Proceedings", "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity", "6": "[Reserved]",
    "7": "Management's Discussion and Analysis", "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data", "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures", "9B": "Other Information", "9C": "Disclosure Regarding Foreign Jurisdictions",
    "10": "Directors, Executive Officers and Corporate Governance", "11": "Executive Compensation",
    "12": "Security Ownership", "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services", "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

# "Item 1A." / "ITEM 7 -" / "Item 2.02" at the start of a line
# [^\S\n] = any whitespace but a line break, Unicode spaces included (thin \u2009, en \u2002, no-break \u00a0...)
ITEM_RE = re.compile(r"^[^\S\n]*item[^\S\n]+(\d{1,2}(?:\.\d{2})?[A-Ca-c]?)[^\S\n]*[.:\-\u2013\u2014]?", re.I | re.M)
# Page footers such as "2025 FORM 10-K 23" (GE)
FORM_FOOTER_RE = re.compile(r"^[ \t]*(?:\d{4}[ \t]+)?FORM[ \t]+10-K[ \t]+\d{1,3}[ \t]*$\n?", re.M)
# Running page headers/footers such as "15 | PART I | Item 1A" or "PART II | Item 7 | 42"
PAGE_FURNITURE_RE = re.compile(
    r"^[ \t]*(?:\d{1,3}[ \t]*\|[ \t]*)?PART[ \t]+[IVX]+(?:[ \t]*\|[ \t]*Item[ \t]+\w+)?(?:[ \t]*\|[ \t]*\d{1,3})?[ \t]*$\n?",
    re.I | re.M)
UNICODE_SPACES = re.compile(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000]")


@dataclass
class Section:
    item: str
    title: str
    text: str
    url: str | None = None  # set when the text came from somewhere other than the main document (an EX-13)
    source_sha256: str | None = None  # likewise


# Section titles as standalone heading lines, for 10-Ks laid out as annual reports (Citi, GE, Honeywell...):
# the body uses titles like "RISK FACTORS" and the Item numbers only appear in a cross-reference index.
_APOS = "['\u2019]?"
TITLE_PATTERNS: list[tuple[str | None, str]] = [
    ("1", r"business(?: overview)?"),
    ("1A", r"risk factors"),
    ("1B", r"unresolved staff comments"),
    ("1C", r"cybersecurity(?: risk management(?: and strategy)?)?"),
    ("2", r"properties"),
    ("3", r"legal proceedings"),
    ("4", r"mine safety disclosures"),
    ("5", rf"market for (?:the )?registrant{_APOS}s? common equity.*"),
    ("7", rf"management(?:{_APOS}s)? discussion(?: and analysis)?(?: of financial condition and results of operations)?"),
    ("7A", r"quantitative and qualitative disclosures? about market risks?"),
    ("8", r"(?:consolidated )?financial statements(?: and supplementary data)?"),
    ("9A", r"controls and procedures"),
    ("9B", r"other information"),
    ("10", r"directors, executive officers and corporate governance"),
    ("11", r"executive compensation"),
    ("15", r"exhibits(?:,| and) financial statement schedules"),
    # Common annual-report sections that are not Items, so a section doesn't run on through them
    (None, r"forward[- ]looking statements"),
    (None, r"(?:report of )?independent registered public accounting firm.*"),
    (None, rf"management{_APOS}s (?:annual )?report on internal control.*"),
    (None, rf"management{_APOS}s responsibility for financial statements"),
    (None, r"notes to (?:the )?consolidated financial statements"),
    (None, r"supervision and regulation"),
    (None, r"glossary(?: of terms)?"),
    (None, r"form 10-k cross[- ]reference index"),
    (None, r"signatures"),
    (None, r"sustainability(?: and esg)?"),
    (None, r"managing global risk"),
    (None, r"human capital(?: resources)?(?: and management)?"),
    (None, r"exhibit index"),
]
# Optional "1A." / "Item 1A." prefix, then the title, alone on its line (no page numbers after it)
# A space inside a title may also be a line break: long headings wrap ("...OF FINANCIAL CONDITION \nAND RESULTS...").
_WRAP = r"(?:[^\S\n]+\n?|\n)[^\S\n]*"


def _wrapping(pat: str) -> str:
    return re.sub(r"(?<!\[-) (?!\])", lambda _: _WRAP, pat)  # not inside "[- ]"


TITLE_RE = re.compile(
    r"^[^\S\n]*(?:item[^\S\n]*)?(?:\d{1,2}[A-C]?[.:]?[^\S\n]*)?(?:"
    + "|".join(f"(?P<t{i}>{_wrapping(pat)})" for i, (_, pat) in enumerate(TITLE_PATTERNS))
    # Chevron's page headers put a link back to the contents on the same line as the title
    + r")[^\S\n]*[.:]?[^\S\n]*(?:Financial Table of Contents[^\S\n]*)?$",
    re.I | re.M,
)
# Run-in headings (GE): an upper-case title ending in a full stop, at the start of a paragraph that continues on
# the same line, e.g. "RISK FACTORS. The following discussion..." or "MANAGEMENT'S DISCUSSION ... (MD&A). The ..."
RUNIN_RE = re.compile(
    r"^[^\S\n]*(?:"
    + "|".join(f"(?P<t{i}>{_wrapping(pat)})" for i, (_, pat) in enumerate(TITLE_PATTERNS))
    + r")(?:[^\S\n]*\([A-Z&]{2,8}\))?\.[^\S\n]+(?=\S)",
    re.I | re.M,
)
MIN_GOOD_SECTION = 2000  # a 10-K whose Item 1A and Item 7 are both shorter than this didn't split properly


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()  # inline XBRL header data
    for tag in soup.find_all(["p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.insert_after("\n")
    for cell in soup.find_all(["td", "th"]):
        if not cell.find(["p", "div", "br", "li"]):  # those already separate it from the next cell
            cell.insert_after(" ")
    text = soup.get_text()
    text = UNICODE_SPACES.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = PAGE_FURNITURE_RE.sub(lambda m: "" if "|" in m.group(0) else m.group(0), text)
    text = FORM_FOOTER_RE.sub("", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _longest_spans(marks: list[tuple[str | None, int]], text_len: int) -> dict[str, tuple[int, int]]:
    """marks: (key, start) in document order. Runs of the same key collapse into one span (repeated page
    headers); each span ends at the next different key; per key the longest span wins (beats the TOC)."""
    spans: list[tuple[str | None, int]] = []
    for key, start in marks:
        if not spans or spans[-1][0] != key:
            spans.append((key, start))
    best: dict[str, tuple[int, int]] = {}
    for (key, start), nxt in zip(spans, spans[1:] + [None]):
        if key is None:
            continue
        end = nxt[1] if nxt else text_len
        if key not in best or end - start > best[key][1] - best[key][0]:
            best[key] = (start, end)
    return best


def _title_line_re(title: str) -> re.Pattern:
    """A heading line for a specific title, e.g. one a stub Item points to ('under \u201cFinancial Review\u201d')."""
    pat = re.escape(title.strip(" .")).replace("\\ ", r"\s+").replace("'", "['\u2019]").replace("\u2019", "['\u2019]")
    return re.compile(r"^[^\S\n]*(?:item[^\S\n]*\d{1,2}[A-C]?[.:]?[^\S\n]*)?" + pat + r"(?:[^\S\n]*\([A-Z&]{2,8}\))?[^\S\n]*[.:]?[^\S\n]*$",
                      re.I | re.M)


SUBSECTION_GAP = 8000  # about two pages


def _drop_subsection_marks(marks: list[tuple[str | None, int]]) -> list[tuple[str | None, int]]:
    """Annual reports repeat a section's title as a running page header ("Management Discussion" on every IBM page).
    A different title that the same header follows within a page or two is a subsection inside that section
    (IBM's MD&A has "Human Capital" and "Other Information" subsections), not where the section ends."""
    keep = []
    for i, (key, pos) in enumerate(marks):
        prev = keep[-1][0] if keep else None
        nxt = marks[i + 1] if i + 1 < len(marks) else None
        if prev is not None and key != prev and nxt and nxt[0] == prev and nxt[1] - pos <= SUBSECTION_GAP:
            continue
        keep.append((key, pos))
    return keep


def split_by_titles(text: str, extra: list[tuple[str, str]] = ()) -> list[Section]:
    """Fallback for annual-report layouts: split on standalone section titles, mapped to Items.
    `extra`: (item, title) pairs for titles a filing names itself, such as Wells Fargo's 'Financial Review'."""
    marks = []
    for item, title in extra:
        marks.extend((item, m.start()) for m in _title_line_re(title).finditer(text))
    for m in TITLE_RE.finditer(text):
        idx = next(int(name[1:]) for name, value in m.groupdict().items() if value is not None)
        marks.append((TITLE_PATTERNS[idx][0], m.start()))
    for m in RUNIN_RE.finditer(text):
        title = m.group(0)
        if any(c.isalpha() for c in title) and title.upper() == title:  # upper case only, so no ordinary sentence
            idx = next(int(name[1:]) for name, value in m.groupdict().items() if value is not None)
            marks.append((TITLE_PATTERNS[idx][0], m.start()))
    marks.sort(key=lambda km: km[1])
    marks = _drop_subsection_marks(marks)
    sections = []
    for key, (start, end) in sorted(_longest_spans(marks, len(text)).items(), key=lambda kv: kv[1][0]):
        body = text[start:end].strip()
        if len(body) >= 200:
            sections.append(Section(item=key, title=TENK_TITLES.get(key, ""), text=body))
    return sections


def is_well_split(sections: list[Section]) -> bool:
    return any(s.item in ("1A", "7") and len(s.text) >= MIN_GOOD_SECTION for s in sections)


def merge_sections(primary: list[Section], extra: list[Section]) -> list[Section]:
    """Per Item, keep the longer text."""
    by_item = {s.item: s for s in primary}
    for s in extra:
        if s.item not in by_item or len(s.text) > len(by_item[s.item].text):
            by_item[s.item] = s
    return list(by_item.values())


def split_tenk(text: str) -> list[Section]:
    """Item headings first; if they don't yield a real Item 1A or 7, add what the section titles give."""
    sections = split_items(text, "10-K")
    if not is_well_split(sections):
        sections = merge_sections(sections, split_by_titles(text))
    return sections


INCORPORATED_RE = re.compile(r"incorporated (?:herein )?by reference|can be found|annual report to (?:share|stock)holders|"
                             r"reference is made to|refer to (?:pages|the section)", re.I)
ANNUAL_REPORT_RE = re.compile(r"annual report", re.I)
QUOTED_RE = re.compile(r"[\u201c\"]([^\u201d\"]{4,120}?)[.,]?[\u201d\"]")
KEY_ITEMS = ("1A", "7")


def stub_items(sections: list[Section]) -> dict[str, str | None]:
    """Key Items (1A, 7) that are missing or too short to be the real section. Value: the section title the
    stub points to, if it quotes one ('...under \u201cFinancial Review\u201d'), else None."""
    by_item = {s.item: s for s in sections}
    out: dict[str, str | None] = {}
    for item in KEY_ITEMS:
        sec = by_item.get(item)
        if sec is None:
            out[item] = None
        elif len(sec.text) < MIN_GOOD_SECTION:
            quoted = QUOTED_RE.search(sec.text) if INCORPORATED_RE.search(sec.text) else None
            out[item] = quoted.group(1).strip() if quoted else None
    return out


def needs_exhibit_13(sections: list[Section]) -> bool:
    """A key Item is still missing, or is a stub that points to the Annual Report."""
    by_item = {s.item: s for s in sections}
    stubs = stub_items(sections)
    if any(item in by_item and ANNUAL_REPORT_RE.search(by_item[item].text) for item in stubs):
        return True  # e.g. IBM: 1A is fine, but Item 7 says "Refer to pages 6 through 38 of IBM's Annual Report"
    if is_well_split(sections):
        return False
    present = [by_item[i] for i in KEY_ITEMS if i in by_item]
    return not present or any(INCORPORATED_RE.search(s.text) for s in present)


def split_items(text: str, form: str) -> list[Section]:
    """Split on Item headings. A heading's first match is usually the table of contents, so for each
    Item keep the longest span between its heading and the next different Item's heading.

    Consecutive headings of the same Item are one span: some filers (Microsoft) repeat "PART I / Item 1A" at the
    top of every page, and each page must continue the section rather than start a new one."""
    marks = [(m.group(1).upper(), m.start()) for m in ITEM_RE.finditer(text)]
    if form.startswith("10-K"):
        marks = [(k, pos) for k, pos in marks if k in TENK_TITLES]  # "Item 60" in a cross-reference is not an Item
    best = _longest_spans(marks, len(text))
    sections = []
    for key, (start, end) in sorted(best.items(), key=lambda kv: kv[1][0]):
        body = text[start:end].strip()
        if len(body) < 200 and not (key in KEY_ITEMS and INCORPORATED_RE.search(body)):
            continue  # a table-of-contents line, or "Item 4. Not applicable." (but keep a stub that says where 1A/7 is)
        title = TENK_TITLES.get(key, "") if form.startswith("10-K") else ""
        if not title:
            first_line = body.split("\n", 1)[0]
            title = ITEM_RE.sub("", first_line).strip(" .:-\u2013\u2014")[:120]
        sections.append(Section(item=key, title=title, text=body))
    return sections
