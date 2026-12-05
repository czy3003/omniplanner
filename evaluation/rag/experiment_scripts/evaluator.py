"""
evaluation/rag/experiment_scripts/evaluator.py

Single-query RAG evaluation.

Flow:
    Query
      ↓
    embed_query (DashScope)
      ↓
    ChromaDB top-K retrieval
      ↓
    doc_id extraction from metadata["source"]
      ↓
    compare with qrels relevant_ids
      ↓
    IR metrics

Reuses OmniPlanner's real RAG core (tools.rag_tool.embed_query +
get_chroma_collection) rather than reimplementing a retriever.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from evaluation.rag.experiment_scripts import metrics as M

# SciFact source filename prefix/suffix used for doc_id mapping.
_SCIFACT_PREFIX = "scifact_"
_MD_SUFFIX = ".md"


class RetrievedDoc(BaseModel):
    doc_id: str
    rank: int
    distance: float
    source: str
    chunk_id: str | None = None
    category: str | None = None


class QueryEvaluationResult(BaseModel):
    query_id: str
    query: str
    retrieved_ids: list[str] = Field(default_factory=list)
    relevant_ids: list[str] = Field(default_factory=list)
    retrieved_docs: list[RetrievedDoc] = Field(default_factory=list)
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    precision_at_1: float = 0.0
    precision_at_3: float = 0.0
    precision_at_5: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0
    error: str | None = None


def _extract_doc_id(source: str | None) -> str | None:
    """
    Map ChromaDB metadata['source'] to a SciFact document ID.

    OmniPlanner stores source = filename, e.g. "scifact_31715818.md".
    SciFact qrels use the original ID, e.g. "31715818".

    Returns None if the source is not a SciFact document.
    """
    if not source:
        return None

    source = str(source)
    if not source.startswith(_SCIFACT_PREFIX):
        return None
    if not source.endswith(_MD_SUFFIX):
        return None

    return source[len(_SCIFACT_PREFIX) : -len(_MD_SUFFIX)]


def _deduplicate_preserve_order(doc_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            result.append(doc_id)
    return result


def evaluate_query(
    query_id: str,
    query_text: str,
    relevant_ids: list[str],
    *,
    embed_fn,
    collection,
    top_k: int = 5,
) -> QueryEvaluationResult:
    """
    Evaluate a single SciFact query against OmniPlanner RAG.

    Args:
        query_id: SciFact query ID.
        query_text: SciFact query text.
        relevant_ids: Ground-truth relevant document IDs (from qrels).
        embed_fn: Callable(query) -> list[float] (tools.rag_tool.embed_query).
        collection: ChromaDB collection (tools.rag_tool.get_chroma_collection).
        top_k: Number of results to retrieve.

    Returns:
        QueryEvaluationResult with metrics. On error, error field is set
        and retrieved_ids is empty (but NOT silently counted as recall=0
        in aggregation — the experiment layer excludes errored queries).
    """
    try:
        query_vector = embed_fn(query_text)

        collection_count = collection.count()
        if collection_count == 0:
            return QueryEvaluationResult(
                query_id=query_id,
                query=query_text,
                relevant_ids=list(relevant_ids),
                error="ChromaDB collection is empty.",
            )

        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, collection_count),
            include=["metadatas", "distances"],
        )

        metadatas = results.get("metadatas", [[]])[0] or []
        distances = results.get("distances", [[]])[0] or []

        retrieved_docs: list[RetrievedDoc] = []
        retrieved_doc_ids: list[str] = []

        for rank, (metadata, distance) in enumerate(
            zip(metadatas, distances),
            start=1,
        ):
            source = metadata.get("source") if metadata else None
            doc_id = _extract_doc_id(source)

            if doc_id is None:
                # Non-SciFact chunk (e.g., other knowledge base docs).
                # Skip it for SciFact evaluation but keep metadata for debug.
                continue

            retrieved_doc_ids.append(doc_id)
            retrieved_docs.append(
                RetrievedDoc(
                    doc_id=doc_id,
                    rank=rank,
                    distance=float(distance),
                    source=str(source),
                    chunk_id=str(metadata.get("chunk_id")) if metadata else None,
                    category=str(metadata.get("category")) if metadata else None,
                )
            )

        # Deduplicate: same document may appear as multiple chunks.
        unique_doc_ids = _deduplicate_preserve_order(retrieved_doc_ids)

        relevant_set = list(relevant_ids)

        result = QueryEvaluationResult(
            query_id=query_id,
            query=query_text,
            retrieved_ids=unique_doc_ids,
            relevant_ids=relevant_set,
            retrieved_docs=retrieved_docs,
        )

        result.recall_at_1 = M.recall_at_k(unique_doc_ids, relevant_set, 1)
        result.recall_at_3 = M.recall_at_k(unique_doc_ids, relevant_set, 3)
        result.recall_at_5 = M.recall_at_k(unique_doc_ids, relevant_set, 5)
        result.precision_at_1 = M.precision_at_k(unique_doc_ids, relevant_set, 1)
        result.precision_at_3 = M.precision_at_k(unique_doc_ids, relevant_set, 3)
        result.precision_at_5 = M.precision_at_k(unique_doc_ids, relevant_set, 5)
        result.mrr = M.mean_reciprocal_rank(unique_doc_ids, relevant_set)
        result.ndcg_at_5 = M.ndcg_at_k(unique_doc_ids, relevant_set, 5)

        return result

    except Exception as exc:
        return QueryEvaluationResult(
            query_id=query_id,
            query=query_text,
            relevant_ids=list(relevant_ids),
            error=f"{type(exc).__name__}: {exc}",
        )
