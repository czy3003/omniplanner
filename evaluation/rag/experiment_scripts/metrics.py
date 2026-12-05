"""
evaluation/rag/experiment_scripts/metrics.py

Information Retrieval metrics for RAG Retrieval Evaluation.

All functions are pure: they only take retrieved IDs and relevant IDs,
and return a metric value. They do NOT access ChromaDB, LLM, files,
or any global state.
"""

from __future__ import annotations

from typing import Sequence


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """
    Recall@K.

    Fraction of relevant documents that appear in the top-K retrieved results.

    Args:
        retrieved_ids: Retrieved document IDs in rank order.
        relevant_ids: Ground-truth relevant document IDs.
        k: Cutoff rank.

    Returns:
        Recall@K in [0.0, 1.0]. Returns 0.0 if relevant_ids is empty.
    """
    if not relevant_ids:
        return 0.0

    relevant_set = set(relevant_ids)
    top_k = retrieved_ids[:k]
    hit = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hit / len(relevant_set)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """
    Precision@K.

    Fraction of the top-K retrieved results that are relevant.

    Args:
        retrieved_ids: Retrieved document IDs in rank order.
        relevant_ids: Ground-truth relevant document IDs.
        k: Cutoff rank.

    Returns:
        Precision@K in [0.0, 1.0]. Returns 0.0 if k <= 0.
    """
    if k <= 0:
        return 0.0

    relevant_set = set(relevant_ids)
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0

    hit = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hit / len(top_k)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> float:
    """
    Reciprocal Rank of the first relevant document.

    Args:
        retrieved_ids: Retrieved document IDs in rank order.
        relevant_ids: Ground-truth relevant document IDs.

    Returns:
        1 / rank of first relevant document, or 0.0 if none found.
    """
    relevant_set = set(relevant_ids)
    for index, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / index
    return 0.0


def mean_reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> float:
    """
    MRR for a single query (identical to reciprocal_rank).

    The mean is computed across queries in the experiment layer.
    """
    return reciprocal_rank(retrieved_ids, relevant_ids)


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
    relevance_scores: dict[str, int] | None = None,
) -> float:
    """
    nDCG@K (normalized Discounted Cumulative Gain).

    Uses graded relevance from relevance_scores if provided; otherwise
    treats every document in relevant_ids as relevance 1 (binary).

    Args:
        retrieved_ids: Retrieved document IDs in rank order.
        relevant_ids: Ground-truth relevant document IDs.
        k: Cutoff rank.
        relevance_scores: Optional mapping doc_id -> relevance grade.
                          If None, all relevant docs get grade 1.

    Returns:
        nDCG@K in [0.0, 1.0]. Returns 0.0 if no relevant docs.
    """
    if not relevant_ids:
        return 0.0

    if relevance_scores is None:
        relevance_scores = {doc_id: 1 for doc_id in relevant_ids}

    def grade(doc_id: str) -> int:
        return int(relevance_scores.get(doc_id, 0))

    # DCG of retrieved top-K
    top_k = retrieved_ids[:k]
    dcg = 0.0
    for i, doc_id in enumerate(top_k):
        g = grade(doc_id)
        if g > 0:
            dcg += g / _log2(i + 2)  # rank = i+1, discount = log2(rank+1)

    # Ideal DCG: best possible ordering (sorted relevant grades desc)
    ideal_grades = sorted(
        (grade(d) for d in relevant_ids),
        reverse=True,
    )
    idcg = 0.0
    for i, g in enumerate(ideal_grades[:k]):
        if g > 0:
            idcg += g / _log2(i + 2)

    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def _log2(x: float) -> float:
    import math

    return math.log2(x)
