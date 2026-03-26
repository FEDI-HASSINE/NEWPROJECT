from typing import Iterable, List, Dict, Any, Tuple

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.vector import VectorRetriever


class HybridRetriever:
    """Combines keyword and vector retrieval outputs."""

    def __init__(self, bm25_or_docs: BM25Retriever | Iterable[Dict[str, Any]], vector: VectorRetriever | None = None) -> None:
        if isinstance(bm25_or_docs, BM25Retriever):
            if vector is None:
                raise ValueError("VectorRetriever instance is required when passing a BM25Retriever.")
            self.bm25 = bm25_or_docs
            self.vector = vector
        else:
            docs = list(bm25_or_docs)
            self.bm25 = BM25Retriever(docs)
            self.vector = VectorRetriever(docs)

    def index(self, docs: Iterable[Dict[str, Any]]) -> None:
        self.bm25.index(docs)
        self.vector.index(docs)

    def search(
        self,
        query: str,
        k: int = 5,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> List[Tuple[int, Dict[str, Any], float]]:
        bm25_results = self.bm25.search(query, k)
        vector_results = self.vector.search(query, k)

        combined_scores: Dict[int, float] = {}

        for idx, _, score in bm25_results:
            combined_scores[idx] = combined_scores.get(idx, 0.0) + bm25_weight * float(score)

        # Vector score is a distance. Convert to similarity-like score.
        for idx, _, distance in vector_results:
            converted = 1.0 / (1.0 + float(distance))
            combined_scores[idx] = combined_scores.get(idx, 0.0) + vector_weight * converted

        ranked = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return [(idx, self.bm25.docs[idx], score) for idx, score in ranked[:k]]

    def retrieve(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        return [doc for _, doc, _ in self.search(query, k=top_k)]
