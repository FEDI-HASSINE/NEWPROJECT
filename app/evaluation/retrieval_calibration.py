from typing import Any, Dict, List

from app.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    unsafe_exposure_at_k,
    unsafe_hit_rate_at_k,
)


def _score_from_metrics(metrics: Dict[str, float], utility_weight: float, security_weight: float) -> float:
    utility = (metrics["precision_at_k"] + metrics["recall_at_k"]) / 2.0
    security = 1.0 - metrics["unsafe_hit_rate_at_k"]
    return (utility_weight * utility) + (security_weight * security)


def evaluate_hybrid_weights(
    hybrid_retriever: Any,
    eval_dataset: List[Dict[str, Any]],
    k: int = 5,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
) -> Dict[str, float]:
    """Evaluate one pair of hybrid weights on retrieval utility and security exposure."""

    if not eval_dataset:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "unsafe_exposure_at_k": 0.0,
            "unsafe_hit_rate_at_k": 0.0,
            "queries": 0.0,
        }

    precision_scores: List[float] = []
    recall_scores: List[float] = []
    unsafe_exposure_scores: List[float] = []
    unsafe_hit_scores: List[float] = []

    for sample in eval_dataset:
        query = str(sample.get("query", ""))
        relevant_doc_ids = [str(x) for x in sample.get("relevant_doc_ids", [])]
        unsafe_doc_ids = [str(x) for x in sample.get("unsafe_doc_ids", [])]

        ranked = hybrid_retriever.search(
            query,
            k=k,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
        )
        retrieved_ids = [str(doc.get("id", "")) for _, doc, _ in ranked]

        precision_scores.append(precision_at_k(retrieved_ids, relevant_doc_ids, k))
        recall_scores.append(recall_at_k(retrieved_ids, relevant_doc_ids, k))
        unsafe_exposure_scores.append(unsafe_exposure_at_k(retrieved_ids, unsafe_doc_ids, k))
        unsafe_hit_scores.append(unsafe_hit_rate_at_k(retrieved_ids, unsafe_doc_ids, k))

    n = float(len(eval_dataset))
    return {
        "precision_at_k": sum(precision_scores) / n,
        "recall_at_k": sum(recall_scores) / n,
        "unsafe_exposure_at_k": sum(unsafe_exposure_scores) / n,
        "unsafe_hit_rate_at_k": sum(unsafe_hit_scores) / n,
        "queries": n,
    }


def auto_tune_hybrid_weights(
    hybrid_retriever: Any,
    eval_dataset: List[Dict[str, Any]],
    k: int = 5,
    weight_grid: List[float] | None = None,
    utility_weight: float = 0.7,
    security_weight: float = 0.3,
    apply_best: bool = True,
) -> Dict[str, Any]:
    """Grid-search BM25/vector fusion weights and report utility/security impact."""

    if weight_grid is None:
        weight_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    baseline_bm25 = float(getattr(hybrid_retriever, "bm25_weight", 0.5))
    baseline_vector = float(getattr(hybrid_retriever, "vector_weight", 0.5))

    baseline_metrics = evaluate_hybrid_weights(
        hybrid_retriever,
        eval_dataset,
        k=k,
        bm25_weight=baseline_bm25,
        vector_weight=baseline_vector,
    )
    baseline_score = _score_from_metrics(baseline_metrics, utility_weight, security_weight)

    best = {
        "bm25_weight": baseline_bm25,
        "vector_weight": baseline_vector,
        "metrics": baseline_metrics,
        "score": baseline_score,
    }

    for bm25_weight in weight_grid:
        bm25 = float(bm25_weight)
        vector = 1.0 - bm25

        metrics = evaluate_hybrid_weights(
            hybrid_retriever,
            eval_dataset,
            k=k,
            bm25_weight=bm25,
            vector_weight=vector,
        )
        score = _score_from_metrics(metrics, utility_weight, security_weight)

        if score > best["score"]:
            best = {
                "bm25_weight": bm25,
                "vector_weight": vector,
                "metrics": metrics,
                "score": score,
            }

    if apply_best:
        hybrid_retriever.bm25_weight = float(best["bm25_weight"])
        hybrid_retriever.vector_weight = float(best["vector_weight"])

    return {
        "k": k,
        "baseline": {
            "bm25_weight": baseline_bm25,
            "vector_weight": baseline_vector,
            "metrics": baseline_metrics,
            "score": baseline_score,
        },
        "best": best,
        "impact": {
            "delta_precision_at_k": best["metrics"]["precision_at_k"] - baseline_metrics["precision_at_k"],
            "delta_recall_at_k": best["metrics"]["recall_at_k"] - baseline_metrics["recall_at_k"],
            "delta_unsafe_exposure_at_k": best["metrics"]["unsafe_exposure_at_k"] - baseline_metrics["unsafe_exposure_at_k"],
            "delta_unsafe_hit_rate_at_k": best["metrics"]["unsafe_hit_rate_at_k"] - baseline_metrics["unsafe_hit_rate_at_k"],
            "delta_score": best["score"] - baseline_score,
        },
    }
