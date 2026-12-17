"""Hybrid search engine: ingestion, keyword + vector retrieval, fusion."""

from __future__ import annotations

from dataclasses import dataclass

from .bm25 import BM25Index
from .chunking import Chunk, chunk_text
from .embeddings import HashingEmbedder, cosine_similarity


@dataclass(frozen=True)
class Document:
    """A document to ingest."""

    doc_id: str
    text: str
    title: str = ""


@dataclass(frozen=True)
class SearchResult:
    """One ranked chunk returned by a search."""

    chunk_id: str
    doc_id: str
    text: str
    score: float


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists with reciprocal-rank fusion (RRF).

    Each list contributes ``weight / (rrf_k + rank)`` per item, where rank
    starts at 1. RRF only uses positions, so it can combine rankings whose
    raw scores live on incomparable scales (BM25 vs cosine similarity).

    Raises:
        ValueError: If ``rrf_k`` is not positive, a weight is negative, or
            the number of weights does not match the number of lists.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match the number of ranked lists")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must not be negative")

    scores: dict[str, float] = {}
    for weight, ranked in zip(weights, ranked_lists):
        for position, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + weight / (
                rrf_k + position
            )
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def weighted_score_fusion(
    scored_lists: list[list[tuple[str, float]]],
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse scored lists after min-max normalising each list to [0, 1].

    A list whose scores are all equal contributes 1.0 for every item in it
    (they are all equally best). Negative weights are rejected.

    Raises:
        ValueError: If a weight is negative or the number of weights does
            not match the number of lists.
    """
    if weights is None:
        weights = [1.0] * len(scored_lists)
    if len(weights) != len(scored_lists):
        raise ValueError("weights must match the number of scored lists")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must not be negative")

    scores: dict[str, float] = {}
    for weight, scored in zip(weights, scored_lists):
        if not scored:
            continue
        values = [score for _, score in scored]
        low, high = min(values), max(values)
        span = high - low
        for item_id, score in scored:
            normalised = 1.0 if span == 0.0 else (score - low) / span
            scores[item_id] = scores.get(item_id, 0.0) + weight * normalised
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridSearchEngine:
    """Ingest documents, then search their chunks three ways.

    Documents are split into overlapping chunks; each chunk is indexed by
    BM25 (keyword) and by a hashing embedding (vector). Hybrid search
    fuses the two rankings, by default with reciprocal-rank fusion.
    """

    def __init__(
        self,
        chunk_size: int = 60,
        overlap: int = 15,
        embedding_dimension: int = 256,
        rrf_k: int = 60,
    ) -> None:
        # Validate chunking parameters up front by chunking a probe word,
        # so misconfiguration fails at construction, not first ingest.
        chunk_text("probe", "word", chunk_size=chunk_size, overlap=overlap)
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.rrf_k = rrf_k
        self._embedder = HashingEmbedder(dimension=embedding_dimension)
        self._bm25 = BM25Index()
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}
        self._doc_ids: set[str] = set()

    @property
    def document_count(self) -> int:
        return len(self._doc_ids)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def add_document(self, document: Document) -> int:
        """Ingest one document; returns the number of chunks created.

        An empty document is recorded (so its id cannot be reused) but
        produces zero chunks and is never returned by search.

        Raises:
            ValueError: If ``doc_id`` is empty or already ingested.
        """
        if not document.doc_id:
            raise ValueError("doc_id must not be empty")
        if document.doc_id in self._doc_ids:
            raise ValueError(f"duplicate doc_id: {document.doc_id!r}")
        chunks = chunk_text(
            document.doc_id,
            document.text,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        self._doc_ids.add(document.doc_id)
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
            self._bm25.add(chunk.chunk_id, chunk.text)
            self._vectors[chunk.chunk_id] = self._embedder.embed(chunk.text)
        return len(chunks)

    def add_documents(self, documents: list[Document]) -> int:
        """Ingest several documents; returns the total chunks created."""
        return sum(self.add_document(document) for document in documents)

    def _to_results(
        self, scored: list[tuple[str, float]], k: int
    ) -> list[SearchResult]:
        results = []
        for chunk_id, score in scored[:k]:
            chunk = self._chunks[chunk_id]
            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    score=score,
                )
            )
        return results

    @staticmethod
    def _check_k(k: int) -> None:
        if k <= 0:
            raise ValueError("k must be positive")

    def keyword_search(self, query: str, k: int = 5) -> list[SearchResult]:
        """BM25 search over chunks. Empty/unknown queries return []."""
        self._check_k(k)
        return self._to_results(self._bm25.search(query, k=k), k)

    def vector_search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Cosine-similarity search over hashing embeddings.

        Only chunks with positive similarity are returned, so an empty
        query returns an empty list rather than arbitrary chunks.
        """
        self._check_k(k)
        query_vector = self._embedder.embed(query)
        scored = [
            (chunk_id, cosine_similarity(query_vector, vector))
            for chunk_id, vector in self._vectors.items()
        ]
        scored = [(chunk_id, s) for chunk_id, s in scored if s > 0.0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return self._to_results(scored, k)

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        fusion: str = "rrf",
        keyword_weight: float = 1.0,
        vector_weight: float = 1.0,
        candidate_pool: int | None = None,
    ) -> list[SearchResult]:
        """Fuse keyword and vector rankings.

        Args:
            query: Search text.
            k: Number of results to return.
            fusion: ``"rrf"`` for reciprocal-rank fusion (default) or
                ``"weighted"`` for min-max-normalised weighted score
                fusion.
            keyword_weight: Weight of the BM25 ranking in the fusion.
            vector_weight: Weight of the vector ranking in the fusion.
            candidate_pool: How many candidates to pull from each ranking
                before fusing. Defaults to ``max(4 * k, 20)``, capped by
                the number of chunks.

        Raises:
            ValueError: For unknown ``fusion``, non-positive ``k``, or
                negative weights.
        """
        self._check_k(k)
        if fusion not in ("rrf", "weighted"):
            raise ValueError(f"unknown fusion method: {fusion!r}")
        if keyword_weight < 0 or vector_weight < 0:
            raise ValueError("fusion weights must not be negative")
        if not self._chunks:
            return []

        pool = candidate_pool if candidate_pool is not None else max(4 * k, 20)
        if pool <= 0:
            raise ValueError("candidate_pool must be positive")
        pool = min(pool, len(self._chunks))

        keyword = self._bm25.search(query, k=pool)
        vector = [
            (result.chunk_id, result.score)
            for result in self.vector_search(query, k=pool)
        ]
        if fusion == "rrf":
            fused = reciprocal_rank_fusion(
                [
                    [chunk_id for chunk_id, _ in keyword],
                    [chunk_id for chunk_id, _ in vector],
                ],
                rrf_k=self.rrf_k,
                weights=[keyword_weight, vector_weight],
            )
        else:
            fused = weighted_score_fusion(
                [keyword, vector],
                weights=[keyword_weight, vector_weight],
            )
        # With both weights zero every fused score is 0; return nothing
        # rather than an arbitrary ordering of the whole pool.
        fused = [(chunk_id, s) for chunk_id, s in fused if s > 0.0]
        return self._to_results(fused, k)
