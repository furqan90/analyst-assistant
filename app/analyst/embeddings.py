"""Text embeddings. OpenAI in real use; a hash embedder for offline tests."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from .config import settings


class Embedder(Protocol):
    dims: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, model: str, dims: int, batch: int = 128):
        from openai import OpenAI

        self.client = OpenAI(api_key=settings().openai_api_key or None)
        self.model, self.dims, self.batch = model, dims, batch

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + self.batch])
            out.extend(d.embedding for d in resp.data)
        return out


class HashEmbedder:
    """Bag-of-words hashed into a fixed vector. Words shared between texts make vectors close,
    which is enough to test the plumbing without an API key. Not for real retrieval."""

    def __init__(self, dims: int):
        self.dims = dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            v = [0.0] * self.dims
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
                v[h % self.dims] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vectors.append([x / norm for x in v])
        return vectors


def get_embedder() -> Embedder:
    s = settings()
    if s.embedding_provider == "hash":
        return HashEmbedder(s.embedding_dims)
    return OpenAIEmbedder(s.embedding_model, s.embedding_dims)
