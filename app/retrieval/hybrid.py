from typing import Iterable, List, Dict, Any, Tuple
import math

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.vector import VectorRetriever


class HybridRetriever:
    """Combines keyword and vector retrieval with score normalization."""

    def __init__(
        self,
        bm25_or_docs: BM25Retriever | Iterable[Dict[str, Any]],
        vector: VectorRetriever | None = None,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
    ) -> None:
        if isinstance(bm25_or_docs, BM25Retriever):
            if vector is None:
                raise ValueError("VectorRetriever instance is required when passing a BM25Retriever.")
            self.bm25 = bm25_or_docs
            self.vector = vector
        else:
            docs = list(bm25_or_docs)
            self.bm25 = BM25Retriever(docs)
            self.vector = VectorRetriever(docs)

        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    def index(self, docs: Iterable[Dict[str, Any]]) -> None:
        self.bm25.index(docs)
        self.vector.index(docs)

    def _normalize_scores(self, scores: List[float], method: str = "minmax") -> List[float]:
        """Normalize scores in [0,1] for stable weighted fusion."""
        if not scores:
            return []

        if method == "minmax":
            min_score = min(scores)
            max_score = max(scores)
            if max_score == min_score:
                return [0.5] * len(scores)
            return [(s - min_score) / (max_score - min_score) for s in scores]

        if method == "sigmoid":
            return [1.0 / (1.0 + math.exp(-s)) for s in scores]

        if method == "log":
            clipped = [max(0.0, float(s)) for s in scores]
            max_score = max(clipped)
            if max_score == 0:
                return [0.0] * len(clipped)
            return [math.log1p(s) / math.log1p(max_score) for s in clipped]

        return scores

    def search(
        self,
        query: str,
        k: int = 5,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
    ) -> List[Tuple[int, Dict[str, Any], float]]:
        """Hybrid retrieval with per-query score normalization."""
        bm25_results = self.bm25.search(query, k * 2)
        vector_results = self.vector.search(query, k * 2)

        if not bm25_results and not vector_results:
            return []

        w_bm25 = bm25_weight if bm25_weight is not None else self.bm25_weight
        w_vector = vector_weight if vector_weight is not None else self.vector_weight

        doc_scores: Dict[int, Dict[str, float]] = {}

        for idx, _, score in bm25_results:
            if idx not in doc_scores:
                doc_scores[idx] = {"bm25": 0.0, "vector": 0.0}
            doc_scores[idx]["bm25"] = float(score)

        for idx, _, distance in vector_results:
            if idx not in doc_scores:
                doc_scores[idx] = {"bm25": 0.0, "vector": 0.0}
            doc_scores[idx]["vector"] = 1.0 / (1.0 + float(distance))

        ordered_indices = list(doc_scores.keys())
        bm25_scores = [doc_scores[idx]["bm25"] for idx in ordered_indices]
        vector_scores = [doc_scores[idx]["vector"] for idx in ordered_indices]

        normalized_bm25 = self._normalize_scores(bm25_scores, method="log")
        normalized_vector = self._normalize_scores(vector_scores, method="minmax")

        combined: Dict[int, float] = {}
        for i, idx in enumerate(ordered_indices):
            combined[idx] = (w_bm25 * normalized_bm25[i]) + (w_vector * normalized_vector[i])

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return [(idx, self.bm25.docs[idx], score) for idx, score in ranked[:k]]

    def retrieve(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        return [doc for _, doc, _ in self.search(query, k=top_k)]
