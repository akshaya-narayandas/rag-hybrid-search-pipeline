"""Hybrid keyword + vector search for RAG pipelines, stdlib only."""

from .bm25 import BM25Index
from .chunking import Chunk, chunk_text
from .embeddings import HashingEmbedder, cosine_similarity
from .evaluate import (
    EvaluationResult,
    LabelledQuestion,
    evaluate,
    mean_reciprocal_rank,
    recall_at_k,
)
from .search import (
    Document,
    HybridSearchEngine,
    SearchResult,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)

__all__ = [
    "BM25Index",
    "Chunk",
    "Document",
    "EvaluationResult",
    "HashingEmbedder",
    "HybridSearchEngine",
    "LabelledQuestion",
    "SearchResult",
    "chunk_text",
    "cosine_similarity",
    "evaluate",
    "mean_reciprocal_rank",
    "recall_at_k",
    "reciprocal_rank_fusion",
    "weighted_score_fusion",
]

__version__ = "0.1.0"
