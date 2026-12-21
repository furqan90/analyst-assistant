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


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()  # inline XBRL header data
    for tag in soup.find_all(["p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.insert_after("\n")
    text = soup.get_text()
    text = UNICODE_SPACES.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = PAGE_FURNITURE_RE.sub(lambda m: "" if "|" in m.group(0) else m.group(0), text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def split_items(text: str, form: str) -> list[Section]:
    """Split on Item headings. A heading's first match is usually the table of contents, so for each
    Item keep the longest span between its heading and the next different Item's heading.

    Consecutive headings of the same Item are one span: some filers (Microsoft) repeat "PART I / Item 1A" at the
    top of every page, and each page must continue the section rather than start a new one."""
    spans: list[tuple[str, int]] = []  # (item, start), with runs of the same item collapsed
    for m in ITEM_RE.finditer(text):
        key = m.group(1).upper()
        if not spans or spans[-1][0] != key:
            spans.append((key, m.start()))
    best: dict[str, tuple[int, int]] = {}
    for (key, start), nxt in zip(spans, spans[1:] + [None]):
        end = nxt[1] if nxt else len(text)
        if key not in best or end - start > best[key][1] - best[key][0]:
            best[key] = (start, end)
    sections = []
    for key, (start, end) in sorted(best.items(), key=lambda kv: kv[1][0]):
        body = text[start:end].strip()
        if len(body) < 200:  # a table-of-contents line, or "Item 4. Not applicable."
            continue
        title = TENK_TITLES.get(key, "") if form.startswith("10-K") else ""
        if not title:
            first_line = body.split("\n", 1)[0]
            title = ITEM_RE.sub("", first_line).strip(" .:-\u2013\u2014")[:120]
        sections.append(Section(item=key, title=title, text=body))
    return sections
