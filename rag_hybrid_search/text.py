"""Text normalisation helpers shared by the keyword and vector indexes."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A small English stopword list. Function words appear in almost every
# chunk, so they carry little ranking signal and mostly add noise to both
# BM25 scores and hashing embeddings.
STOPWORDS = frozenset(
    """
    a an and are as at be by do does for from how in into is it its of on or
    so than that the their then there these they this to was what when where
    which while who why will with within without would you your
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Split *text* into lowercase alphanumeric content tokens.

    Punctuation and whitespace act as separators and common English
    stopwords are dropped, so ``"How does BM25-style ranking work?"``
    becomes ``["bm25", "style", "ranking", "work"]``. An empty,
    punctuation-only, or stopword-only string yields an empty list.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if token not in STOPWORDS
    ]
