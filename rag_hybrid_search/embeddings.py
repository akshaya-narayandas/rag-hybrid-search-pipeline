"""Hashing embeddings and cosine similarity, implemented from scratch.

A hashing embedding maps each token to a bucket in a fixed-size vector via
a stable hash function, accumulating a signed count per bucket, then
L2-normalises the result. It is a lexical representation: texts sharing
tokens end up close together, but synonyms with no shared tokens do not.
It is *not* a semantic embedding model and needs no training or downloads,
which makes it useful for demonstrating and testing the vector-search half
of a hybrid pipeline with the standard library only.
"""

from __future__ import annotations

import hashlib
import math

from .text import tokenize


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder."""

    def __init__(self, dimension: int = 256) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def embed(self, text: str) -> list[float]:
        """Embed *text* as an L2-normalised vector of length ``dimension``.

        Empty text (or text with no alphanumeric tokens) embeds to the zero
        vector, whose cosine similarity to anything is defined as 0.0.
        """
        vector = [0.0] * self.dimension
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            # Use a separate digest byte for the sign so collisions between
            # unrelated tokens tend to cancel rather than always add up.
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Return the cosine similarity of two equal-length vectors.

    Raises:
        ValueError: If the vectors have different lengths (dimension
            mismatch) or are empty.
    """
    if len(a) != len(b):
        raise ValueError(
            f"dimension mismatch: {len(a)} vs {len(b)}"
        )
    if not a:
        raise ValueError("vectors must not be empty")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
