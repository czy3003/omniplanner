"""
evaluation/rag/experiment_scripts/test_metrics.py

Unit tests for IR metrics. Pure functions, no external dependencies.
"""

from evaluation.rag.experiment_scripts.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_recall_at_k_basic():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = ["a", "c", "z"]

    assert recall_at_k(retrieved, relevant, 1) == 1 / 3
    assert recall_at_k(retrieved, relevant, 3) == 2 / 3
    assert recall_at_k(retrieved, relevant, 5) == 2 / 3


def test_recall_at_k_no_relevant():
    assert recall_at_k(["a", "b"], [], 5) == 0.0


def test_recall_at_k_empty_retrieved():
    assert recall_at_k([], ["a"], 5) == 0.0


def test_recall_at_k_k_larger_than_retrieved():
    retrieved = ["a", "b"]
    relevant = ["a", "b", "c"]
    # K=5 but only 2 retrieved; recall = 2/3
    assert recall_at_k(retrieved, relevant, 5) == 2 / 3


def test_precision_at_k_basic():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = ["a", "c"]

    assert precision_at_k(retrieved, relevant, 1) == 1.0
    assert precision_at_k(retrieved, relevant, 3) == 2 / 3
    assert precision_at_k(retrieved, relevant, 5) == 2 / 5


def test_precision_at_k_zero_k():
    assert precision_at_k(["a"], ["a"], 0) == 0.0


def test_mrr_first_hit_rank1():
    retrieved = ["a", "b", "c"]
    relevant = ["a"]
    assert mean_reciprocal_rank(retrieved, relevant) == 1.0


def test_mrr_first_hit_rank2():
    retrieved = ["b", "a", "c"]
    relevant = ["a"]
    assert mean_reciprocal_rank(retrieved, relevant) == 0.5


def test_mrr_no_hit():
    retrieved = ["x", "y"]
    relevant = ["a"]
    assert mean_reciprocal_rank(retrieved, relevant) == 0.0


def test_ndcg_at_k_binary_perfect():
    retrieved = ["a", "b", "c"]
    relevant = ["a", "b", "c"]
    # All relevant at top ranks → nDCG = 1.0
    assert abs(ndcg_at_k(retrieved, relevant, 5) - 1.0) < 1e-9


def test_ndcg_at_k_binary_no_relevant():
    retrieved = ["x", "y", "z"]
    relevant = ["a"]
    assert ndcg_at_k(retrieved, relevant, 5) == 0.0


def test_ndcg_at_k_empty_relevant():
    assert ndcg_at_k(["a", "b"], [], 5) == 0.0


def test_ndcg_at_k_partial():
    retrieved = ["a", "b"]
    relevant = ["a", "b", "c"]
    # DCG = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309
    # IDCG (ideal: a,b,c at ranks 1,2,3) = 1 + 0.6309 + 0.5 = 2.1309
    # nDCG = 1.6309 / 2.1309
    expected = (1.0 + 1.0 / 1.5849625007211563) / (
        1.0 + 1.0 / 1.5849625007211563 + 1.0 / 2.0
    )
    assert abs(ndcg_at_k(retrieved, relevant, 5) - expected) < 1e-9


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {test.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
