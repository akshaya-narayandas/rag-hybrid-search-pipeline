"""One-command demo over the included SAMPLE corpus.

Run from the project root:

    python -m rag_hybrid_search.demo

The corpus and questions are sample data (see ``sample_data.py``); the
metrics printed here describe only that small labelled sample set.
"""

from __future__ import annotations

from .evaluate import evaluate
from .sample_data import SAMPLE_DOCUMENTS, SAMPLE_QUESTIONS
from .search import HybridSearchEngine, SearchResult

DEMO_QUERIES = [
    "How does reciprocal rank fusion merge keyword and vector rankings?",
    "Why overlap chunks when splitting documents?",
    "exact error codes and product names keyword matching",
]


def _print_results(label: str, results: list[SearchResult]) -> None:
    print(f"  {label}:")
    if not results:
        print("    (no results)")
    for rank, result in enumerate(results, start=1):
        print(f"    {rank}. {result.chunk_id}  score={result.score:.4f}")


def main() -> None:
    engine = HybridSearchEngine(chunk_size=40, overlap=10)
    chunk_total = engine.add_documents(SAMPLE_DOCUMENTS)
    print("Hybrid search demo (sample data)")
    print(
        f"Ingested {engine.document_count} sample documents "
        f"into {chunk_total} chunks."
    )
    print()

    for query in DEMO_QUERIES:
        print(f"Query: {query}")
        _print_results("keyword (BM25)", engine.keyword_search(query, k=3))
        _print_results("vector (hashing)", engine.vector_search(query, k=3))
        _print_results("hybrid (RRF)", engine.hybrid_search(query, k=3))
        print()

    print(
        f"Evaluation on the included {len(SAMPLE_QUESTIONS)}-question "
        "labelled sample set:"
    )
    for method in ("keyword", "vector", "hybrid"):
        result = evaluate(engine, SAMPLE_QUESTIONS, k=5, method=method)
        print(
            f"  {method:<8} recall@5={result.recall_at_k:.3f}  "
            f"MRR={result.mrr:.3f}"
        )
    print(
        "Note: sample-set metrics only. Hashing embeddings are lexical, "
        "not semantic embeddings."
    )


if __name__ == "__main__":
    main()
