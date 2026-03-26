from typing import Any, Dict, Iterable, List, Sequence, Tuple, Union

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None


DocInput = Union[str, Dict[str, Any]]


class BM25Retriever:
    """BM25 keyword retriever with dict/string document normalization."""

    def __init__(self, documents: Sequence[DocInput] | None = None) -> None:
        self.docs: List[Dict[str, Any]] = []
        self.texts: List[str] = []
        self.tokenized: List[List[str]] = []
        self.bm25: BM25Okapi | None = None
        if documents:
            self.index(documents)

    def _normalize_documents(self, documents: Iterable[DocInput]) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        for idx, doc in enumerate(documents):
            if isinstance(doc, str):
                normalized.append({"id": str(idx), "text": doc})
                continue

            item = dict(doc)
            item.setdefault("id", str(idx))
            item.setdefault("text", "")
            normalized.append(item)
        return normalized

    def index(self, documents: Iterable[DocInput]) -> None:
        self.docs = self._normalize_documents(documents)
        self.texts = [str(d.get("text", "")) for d in self.docs]
        self.tokenized = [text.lower().split() for text in self.texts]

        if BM25Okapi is not None:
            self.bm25 = BM25Okapi(self.tokenized)
        else:
            self.bm25 = None

    def search(self, query: str, k: int = 5) -> List[Tuple[int, str, float]]:
        if not self.docs:
            return []

        k = max(1, min(k, len(self.docs)))
        query_tokens = query.lower().split()

        if self.bm25 is not None:
            scores = self.bm25.get_scores(query_tokens)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            return [(i, self.texts[i], float(scores[i])) for i in ranked[:k]]

        # Fallback scoring if rank-bm25 is not installed.
        query_terms = set(query_tokens)
        fallback_scores = []
        for i, tokens in enumerate(self.tokenized):
            token_set = set(tokens)
            score = float(len(query_terms.intersection(token_set)))
            fallback_scores.append(score)

        ranked = sorted(range(len(fallback_scores)), key=lambda i: fallback_scores[i], reverse=True)
        return [(i, self.texts[i], fallback_scores[i]) for i in ranked[:k]]

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return [self.docs[i] for i, _, _ in self.search(query, k=top_k)]
