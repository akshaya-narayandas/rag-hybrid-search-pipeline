"""BM25 keyword search, implemented from scratch.

BM25 scores a document for a query by summing, over query terms, an
inverse-document-frequency weight multiplied by a saturated term-frequency
component that is normalised by document length. The implementation here
follows that standard formulation with configurable ``k1`` (term-frequency
saturation) and ``b`` (length normalisation strength).
"""

from __future__ import annotations

import math
from collections import Counter

from .text import tokenize


class BM25Index:
    """An in-memory BM25 index over short texts (typically chunks)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0.0 and 1.0")
        self.k1 = k1
        self.b = b
        self._term_counts: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_frequency: Counter[str] = Counter()
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._term_counts)

    def add(self, doc_id: str, text: str) -> None:
        """Add a document to the index.

        Raises:
            ValueError: If ``doc_id`` is empty or already present. Duplicate
                ids are rejected rather than silently overwriting, because
                silently dropping a document would corrupt the idf counts.
        """
        if not doc_id:
            raise ValueError("doc_id must not be empty")
        if doc_id in self._term_counts:
            raise ValueError(f"duplicate doc_id: {doc_id!r}")
        tokens = tokenize(text)
        counts = Counter(tokens)
        self._term_counts[doc_id] = counts
        self._doc_lengths[doc_id] = len(tokens)
        self._total_length += len(tokens)
        for term in counts:
            self._doc_frequency[term] += 1

    def _idf(self, term: str) -> float:
        """Smoothed inverse document frequency; always positive."""
        n_docs = len(self._term_counts)
        doc_freq = self._doc_frequency.get(term, 0)
        return math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def score(self, query: str, doc_id: str) -> float:
        """Return the BM25 score of one indexed document for *query*.

        Raises:
            KeyError: If ``doc_id`` is not in the index.
        """
        if doc_id not in self._term_counts:
            raise KeyError(doc_id)
        if not self._term_counts:
            return 0.0
        avg_length = self._total_length / len(self._term_counts)
        counts = self._term_counts[doc_id]
        length = self._doc_lengths[doc_id]
        total = 0.0
        for term in tokenize(query):
            freq = counts.get(term, 0)
            if freq == 0:
                continue
            denominator = freq + self.k1 * (
                1.0 - self.b + self.b * (length / avg_length if avg_length else 0.0)
            )
            total += self._idf(term) * (freq * (self.k1 + 1.0)) / denominator
        return total

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Return the top-``k`` ``(doc_id, score)`` pairs for *query*.

        Only documents with a positive score are returned, so an empty
        query, a query of unknown terms, or an empty index all return an
        empty list. ``k`` larger than the index simply returns everything
        that matches. Ties break on ``doc_id`` for deterministic output.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        scored = [
            (doc_id, self.score(query, doc_id)) for doc_id in self._term_counts
        ]
        scored = [(doc_id, s) for doc_id, s in scored if s > 0.0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]
