"""Retrieval evaluation: recall@k and mean reciprocal rank (MRR)."""

from __future__ import annotations

from dataclasses import dataclass

from .search import HybridSearchEngine


@dataclass(frozen=True)
class LabelledQuestion:
    """A sample question with the document ids known to be relevant."""

    question: str
    relevant_doc_ids: frozenset[str]


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregate metrics over a labelled question set."""

    method: str
    k: int
    question_count: int
    recall_at_k: float
    mrr: float


def recall_at_k(
    retrieved_ids: list[str], relevant_ids: set[str] | frozenset[str], k: int
) -> float:
    """Fraction of relevant ids found in the first ``k`` retrieved ids.

    Raises:
        ValueError: If ``k`` is not positive or ``relevant_ids`` is empty
            (recall is undefined when nothing is relevant).
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")
    found = set(retrieved_ids[:k]) & set(relevant_ids)
    return len(found) / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str], relevant_ids: set[str] | frozenset[str]
) -> float:
    """1/rank of the first relevant id, or 0.0 if none was retrieved."""
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")
    for position, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_ids:
            return 1.0 / position
    return 0.0


def mean_reciprocal_rank(
    rankings: list[list[str]],
    relevant_sets: list[set[str] | frozenset[str]],
) -> float:
    """Mean reciprocal rank over paired rankings and relevant sets.

    Raises:
        ValueError: If the inputs differ in length or are empty.
    """
    if len(rankings) != len(relevant_sets):
        raise ValueError("rankings and relevant_sets must have equal length")
    if not rankings:
        raise ValueError("at least one ranking is required")
    total = sum(
        reciprocal_rank(ranking, relevant)
        for ranking, relevant in zip(rankings, relevant_sets)
    )
    return total / len(rankings)


def _unique_doc_ids(results) -> list[str]:
    """Doc ids from chunk results, de-duplicated, order preserved.

    Evaluation is at document level: several chunks of the same document
    should count once, at the position of the best-ranked chunk.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for result in results:
        if result.doc_id not in seen:
            seen.add(result.doc_id)
            ordered.append(result.doc_id)
    return ordered


def evaluate(
    engine: HybridSearchEngine,
    questions: list[LabelledQuestion],
    k: int = 5,
    method: str = "hybrid",
) -> EvaluationResult:
    """Evaluate one search method against labelled questions.

    ``method`` is one of ``"keyword"``, ``"vector"`` or ``"hybrid"``.
    More chunks than ``k`` are requested from the engine so that, after
    de-duplicating to document level, at least ``k`` documents can be
    considered when they exist.

    Raises:
        ValueError: For an unknown method, non-positive ``k``, or an
            empty question set.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not questions:
        raise ValueError("at least one labelled question is required")
    search = {
        "keyword": engine.keyword_search,
        "vector": engine.vector_search,
        "hybrid": engine.hybrid_search,
    }.get(method)
    if search is None:
        raise ValueError(f"unknown method: {method!r}")

    chunk_pool = max(engine.chunk_count, k)
    rankings = [
        _unique_doc_ids(search(q.question, k=chunk_pool)) for q in questions
    ]
    relevant = [q.relevant_doc_ids for q in questions]
    recall = sum(
        recall_at_k(ranking, rel, k) for ranking, rel in zip(rankings, relevant)
    ) / len(questions)
    return EvaluationResult(
        method=method,
        k=k,
        question_count=len(questions),
        recall_at_k=recall,
        mrr=mean_reciprocal_rank(rankings, relevant),
    )
