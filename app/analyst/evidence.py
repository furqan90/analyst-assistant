"""Evidence composer: keep only citations that point at real sources, list what was cited,
and flag an answer that cites nothing."""
from __future__ import annotations

import re
from typing import Any

CITE_RE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def compose(answer: str, sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cited: list[str] = []
    unknown: list[str] = []

    def keep_known(m: re.Match) -> str:
        ids = [i.strip() for i in m.group(1).split(",")]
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
