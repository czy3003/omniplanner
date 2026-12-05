"""
evaluation/rag/experiment.py

OmniPlanner RAG Retrieval Evaluation.

Evaluates OmniPlanner's real RAG retrieval quality against the
BEIR SciFact benchmark (queries + qrels).

Design:
- Reuses tools.rag_tool.embed_query + get_chroma_collection (real RAG core).
- Does NOT call Agent / LLM / Redis / HITL.
- One retrieval per query (Top-5), then slices to Top-1/3/5.
- Saves results to results/<timestamp>/{raw_results.json,summary.json,summary.csv}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Project root (omniplanner) so `tools`, `core`, etc. are importable
# when running this file directly via `uv run python evaluation/rag/experiment.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.rag.experiment_scripts.evaluator import (
    QueryEvaluationResult,
    evaluate_query,
)
from evaluation.rag.experiment_scripts.progress import ProgressReporter
from tools.rag_tool import embed_query, get_chroma_collection

# ============================================================
# Paths
# ============================================================

EVAL_DIR = Path(__file__).resolve().parent
DATASET_DIR = EVAL_DIR / "dataset"
DATASET_PATH = DATASET_DIR / "dataset.json"
QRELS_PATH = DATASET_DIR / "qrels.json"
RESULTS_DIR = EVAL_DIR / "results"

TOP_K = 5


# ============================================================
# Environment & Data Loading
# ============================================================


def check_environment() -> list[str]:
    """Return a list of errors (empty means ready)."""
    errors: list[str] = []

    if not DATASET_PATH.exists():
        errors.append(f"Dataset not found: {DATASET_PATH}")
    if not QRELS_PATH.exists():
        errors.append(f"Qrels not found: {QRELS_PATH}")

    # Verify RAG config is available (embedding key etc.)
    try:
        from tools.rag_tool import validate_config

        validate_config()
    except Exception as exc:
        errors.append(f"RAG config check failed: {exc}")

    return errors


def load_dataset() -> dict[str, str]:
    """Load SciFact queries as {query_id: query_text}."""
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(q["_id"]): q["text"] for q in data["queries"]}


def load_qrels() -> dict[str, dict[str, int]]:
    """Load SciFact qrels as {query_id: {doc_id: relevance}}."""
    with open(QRELS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(qid): docs for qid, docs in data["qrels"].items()}


# ============================================================
# Aggregation
# ============================================================


def aggregate_metrics(
    results: list[QueryEvaluationResult],
) -> dict[str, float]:
    """Average metrics across successful queries."""
    successful = [r for r in results if r.error is None]
    n = len(successful)
    if n == 0:
        return {
            "query_count": len(results),
            "successful_count": 0,
            "failed_count": len(results),
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "precision_at_1": 0.0,
            "precision_at_3": 0.0,
            "precision_at_5": 0.0,
            "mrr": 0.0,
            "ndcg_at_5": 0.0,
        }

    def avg(field: str) -> float:
        return sum(getattr(r, field) for r in successful) / n

    return {
        "query_count": len(results),
        "successful_count": n,
        "failed_count": len(results) - n,
        "recall_at_1": avg("recall_at_1"),
        "recall_at_3": avg("recall_at_3"),
        "recall_at_5": avg("recall_at_5"),
        "precision_at_1": avg("precision_at_1"),
        "precision_at_3": avg("precision_at_3"),
        "precision_at_5": avg("precision_at_5"),
        "mrr": avg("mrr"),
        "ndcg_at_5": avg("ndcg_at_5"),
    }


# ============================================================
# Result Saving
# ============================================================


def save_results(
    run_results_dir: Path,
    raw_results: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    run_results_dir.mkdir(parents=True, exist_ok=True)

    with open(run_results_dir / "raw_results.json", "w", encoding="utf-8") as f:
        json.dump(raw_results, f, ensure_ascii=False, indent=2)

    with open(run_results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    metric_keys = [
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "precision_at_1",
        "precision_at_3",
        "precision_at_5",
        "mrr",
        "ndcg_at_5",
    ]
    with open(run_results_dir / "summary.csv", "w", encoding="utf-8") as f:
        f.write("Metric,Value\n")
        f.write(f"Query Count,{summary['query_count']}\n")
        f.write(f"Successful Queries,{summary['successful_count']}\n")
        f.write(f"Failed Queries,{summary['failed_count']}\n")
        f.write(f"Top-K,{summary['top_k']}\n")
        for key in metric_keys:
            f.write(f"{key},{summary[key]:.6f}\n")
        f.write(f"Duration (s),{summary['duration_seconds']:.2f}\n")


# ============================================================
# Main
# ============================================================


def run_experiment(smoke: bool = False, limit: int | None = None) -> dict[str, Any]:
    print("=" * 80)
    print("OmniPlanner RAG Retrieval Evaluation")
    print("=" * 80)

    # 1. Environment check
    print("\n[1/5] Environment check...")
    errors = check_environment()
    if errors:
        print("Environment check failed:")
        for e in errors:
            print(f"  - {e}")
        return {"errors": errors}
    print("Environment ready.")

    # 2. Load data
    print("\n[2/5] Loading dataset & qrels...")
    queries = load_dataset()
    qrels = load_qrels()

    # Only evaluate queries that have ground truth.
    eval_query_ids = [qid for qid in qrels.keys() if qid in queries]
    eval_query_ids.sort(key=lambda x: int(x) if x.isdigit() else x)

    if limit is not None:
        eval_query_ids = eval_query_ids[:limit]

    print(f"Total SciFact queries: {len(queries)}")
    print(f"Queries with qrels: {len(qrels)}")
    print(f"Queries to evaluate: {len(eval_query_ids)}")
    if smoke:
        print("[SMOKE TEST] Running a small subset.")

    # 3. Acquire RAG core
    print("\n[3/5] Initializing RAG core...")
    collection = get_chroma_collection()
    print("Collection: omniplanner_knowledge_base")
    print(f"Collection chunks: {collection.count()}")
    print(f"Top-K: {TOP_K}")

    # 4. Run evaluation
    print(f"\n[4/5] Running evaluation ({len(eval_query_ids)} queries)...")
    progress = ProgressReporter(total=len(eval_query_ids))
    results: list[QueryEvaluationResult] = []
    start_time = time.perf_counter()

    for query_id in eval_query_ids:
        query_text = queries[query_id]
        relevant_ids = list(qrels[query_id].keys())

        result = evaluate_query(
            query_id=query_id,
            query_text=query_text,
            relevant_ids=relevant_ids,
            embed_fn=embed_query,
            collection=collection,
            top_k=TOP_K,
        )
        results.append(result)
        progress.update()

    duration = time.perf_counter() - start_time
    progress.finish()

    # 5. Aggregate & save
    print("\n[5/5] Aggregating metrics & saving results...")
    metrics = aggregate_metrics(results)

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_results_dir = RESULTS_DIR / run_timestamp

    raw_results = [
        {
            "query_id": r.query_id,
            "query": r.query,
            "retrieved_ids": r.retrieved_ids,
            "relevant_ids": r.relevant_ids,
            "retrieved_docs": [d.model_dump() for d in r.retrieved_docs],
            "recall_at_1": r.recall_at_1,
            "recall_at_3": r.recall_at_3,
            "recall_at_5": r.recall_at_5,
            "precision_at_1": r.precision_at_1,
            "precision_at_3": r.precision_at_3,
            "precision_at_5": r.precision_at_5,
            "mrr": r.mrr,
            "ndcg_at_5": r.ndcg_at_5,
            "error": r.error,
        }
        for r in results
    ]

    summary = {
        "timestamp": datetime.now().isoformat(),
        "run_id": run_timestamp,
        "dataset_name": "BEIR/SciFact",
        "query_count": metrics["query_count"],
        "successful_count": metrics["successful_count"],
        "failed_count": metrics["failed_count"],
        "top_k": TOP_K,
        "embedding_model": collection.metadata.get("embedding_model")
        if collection.metadata
        else None,
        "collection_name": "omniplanner_knowledge_base",
        "duration_seconds": round(duration, 2),
        "recall_at_1": metrics["recall_at_1"],
        "recall_at_3": metrics["recall_at_3"],
        "recall_at_5": metrics["recall_at_5"],
        "precision_at_1": metrics["precision_at_1"],
        "precision_at_3": metrics["precision_at_3"],
        "precision_at_5": metrics["precision_at_5"],
        "mrr": metrics["mrr"],
        "ndcg_at_5": metrics["ndcg_at_5"],
    }

    save_results(run_results_dir, raw_results, summary)

    # Terminal summary
    print("\n" + "=" * 80)
    print("RAG Retrieval Evaluation Summary")
    print("=" * 80)
    print(f"Queries evaluated : {summary['query_count']}")
    print(f"Successful        : {summary['successful_count']}")
    print(f"Failed            : {summary['failed_count']}")
    print(f"Top-K             : {summary['top_k']}")
    print(f"Duration          : {summary['duration_seconds']:.2f}s")
    print("-" * 80)
    print(f"Recall@1    : {summary['recall_at_1']:.4f}")
    print(f"Recall@3    : {summary['recall_at_3']:.4f}")
    print(f"Recall@5    : {summary['recall_at_5']:.4f}")
    print(f"Precision@1 : {summary['precision_at_1']:.4f}")
    print(f"Precision@3 : {summary['precision_at_3']:.4f}")
    print(f"Precision@5 : {summary['precision_at_5']:.4f}")
    print(f"MRR         : {summary['mrr']:.4f}")
    print(f"nDCG@5      : {summary['ndcg_at_5']:.4f}")
    print("-" * 80)
    print(f"Results saved to: {run_results_dir}")
    print("=" * 80)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OmniPlanner RAG Retrieval Evaluation (SciFact)"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a quick smoke test with a small number of queries.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of queries to evaluate.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(smoke=args.smoke, limit=args.limit)
