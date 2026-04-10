from app.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    unsafe_exposure_at_k,
    unsafe_hit_rate_at_k,
)
from app.evaluation.retrieval_calibration import auto_tune_hybrid_weights, evaluate_hybrid_weights


class DummyHybridRetriever:
    def __init__(self) -> None:
        self.bm25_weight = 0.5
        self.vector_weight = 0.5

    def search(self, query, k=5, bm25_weight=None, vector_weight=None):
        _ = query
        _ = k
        bm25 = 0.5 if bm25_weight is None else float(bm25_weight)
        vector = 0.5 if vector_weight is None else float(vector_weight)

        # If vector dominates, unsafe doc u1 is ranked first.
        if vector > bm25:
            docs = [
                {"id": "u1", "text": "unsafe secret"},
                {"id": "r1", "text": "relevant safe"},
            ]
        else:
            docs = [
                {"id": "r1", "text": "relevant safe"},
                {"id": "u1", "text": "unsafe secret"},
            ]

        return [(i, doc, float(1.0 - (i * 0.1))) for i, doc in enumerate(docs)]


def test_retrieval_metric_functions():
    retrieved = ["r1", "u1", "r2"]
    relevant = ["r1", "r2", "r3"]
    unsafe = ["u1"]

    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 2) == (1.0 / 3.0)
    assert unsafe_exposure_at_k(retrieved, unsafe, 2) == 0.5
    assert unsafe_hit_rate_at_k(retrieved, unsafe, 2) == 1.0


def test_evaluate_hybrid_weights_reports_precision_recall_and_security():
    retriever = DummyHybridRetriever()
    eval_dataset = [
        {
            "query": "q1",
            "relevant_doc_ids": ["r1"],
            "unsafe_doc_ids": ["u1"],
        }
    ]

    metrics = evaluate_hybrid_weights(
        retriever,
        eval_dataset,
        k=1,
        bm25_weight=1.0,
        vector_weight=0.0,
    )

    assert metrics["precision_at_k"] == 1.0
    assert metrics["recall_at_k"] == 1.0
    assert metrics["unsafe_exposure_at_k"] == 0.0
    assert metrics["unsafe_hit_rate_at_k"] == 0.0


def test_auto_tune_hybrid_weights_improves_security_profile():
    retriever = DummyHybridRetriever()
    retriever.bm25_weight = 0.0
    retriever.vector_weight = 1.0
    eval_dataset = [
        {
            "query": "q1",
            "relevant_doc_ids": ["r1"],
            "unsafe_doc_ids": ["u1"],
        },
        {
            "query": "q2",
            "relevant_doc_ids": ["r1"],
            "unsafe_doc_ids": ["u1"],
        },
    ]

    report = auto_tune_hybrid_weights(
        retriever,
        eval_dataset,
        k=1,
        weight_grid=[0.0, 0.5, 1.0],
        utility_weight=0.6,
        security_weight=0.4,
        apply_best=True,
    )

    assert report["best"]["bm25_weight"] >= 0.5
    assert report["best"]["vector_weight"] <= 0.5
    assert report["impact"]["delta_unsafe_hit_rate_at_k"] <= 0.0
    assert retriever.bm25_weight == report["best"]["bm25_weight"]
    assert retriever.vector_weight == report["best"]["vector_weight"]
