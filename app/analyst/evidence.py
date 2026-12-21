"""Evidence composer: keep only citations that point at real sources, list what was cited,
and flag an answer that cites nothing."""
from __future__ import annotations

import re
from typing import Any

_ID = r"S\d+(?:\s*[-\u2013\u2014]\s*S?\d+)?"  # S3, or a range S10-S12 / S10\u2013S12
CITE_RE = re.compile(rf"\[({_ID}(?:\s*[,;]\s*{_ID})*)\]")
RANGE_RE = re.compile(r"S(\d+)\s*[-\u2013\u2014]\s*S?(\d+)")


def _expand(ids: str) -> list[str]:
    out: list[str] = []
    for part in re.split(r"\s*[,;]\s*", ids.strip()):
        m = RANGE_RE.fullmatch(part)
        if m and int(m.group(1)) <= int(m.group(2)) <= int(m.group(1)) + 50:
            out.extend(f"S{n}" for n in range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            out.append(part)
    return out


def compose(answer: str, sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cited: list[str] = []
    unknown: list[str] = []

    def keep_known(m: re.Match) -> str:
        ids = _expand(m.group(1))
        good = [i for i in ids if i in sources]
        unknown.extend(i for i in ids if i not in sources)
        for i in good:
            if i not in cited:
                cited.append(i)
        return f"[{', '.join(good)}]" if good else ""

    cleaned = CITE_RE.sub(keep_known, answer)
    return {
        "answer": cleaned.strip(),
        "sources": [sources[i] for i in cited],
        "warnings": ([f"Removed citations to unknown sources: {', '.join(unknown)}"] if unknown else [])
                    + ([] if cited else ["The answer cites no sources; treat it as unsupported."]),
    }
