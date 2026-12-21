"""Split a section into overlapping chunks on paragraph boundaries."""
from __future__ import annotations


def chunk_text(text: str, max_chars: int = 4000, overlap_chars: int = 400) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        while len(para) > max_chars:  # one very long paragraph: hard split
            head, para = para[:max_chars], para[max_chars - overlap_chars:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if current and len(current) + len(para) + 2 > max_chars:
            chunks.append(current)
            tail = current[-overlap_chars:]
            current = tail[tail.find(" ") + 1:] + "\n\n" + para if overlap_chars else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks
