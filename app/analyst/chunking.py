"""Split a section into overlapping chunks on paragraph boundaries, keeping each chunk's position."""
from __future__ import annotations

import re


def chunk_spans(text: str, max_chars: int = 4000, overlap_chars: int = 400) -> list[tuple[int, int]]:
    """(start, end) of each chunk. `text[start:end]` is the chunk, word for word."""
    spans: list[tuple[int, int]] = []
    current: tuple[int, int] | None = None
    for block in re.finditer(r"(?:(?!\n\n).)+", text, re.S):
        body = block.group()
        start = block.start() + len(body) - len(body.lstrip())
        end = block.start() + len(body.rstrip())
        if start >= end:
            continue
        while end - start > max_chars:  # one very long paragraph: hard split
            if current:
                spans.append(current)
                current = None
            spans.append((start, start + max_chars))
            start += max_chars - overlap_chars
        if current and end - current[0] > max_chars:
            spans.append(current)
            if overlap_chars:  # start the overlap on a whole word
                tail = max(current[0], current[1] - overlap_chars)
                start = text.find(" ", tail, current[1]) + 1 or tail
            current = (start, end)
        else:
            current = (current[0] if current else start, end)
    if current:
        spans.append(current)
    return spans


def chunk_text(text: str, max_chars: int = 4000, overlap_chars: int = 400) -> list[str]:
    return [text[start:end] for start, end in chunk_spans(text, max_chars, overlap_chars)]
