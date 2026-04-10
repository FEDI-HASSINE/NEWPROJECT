import importlib
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union


DocInput = Union[str, Dict[str, Any]]


class VectorRetriever:
    """Embedding retriever with lazy-loading of heavy dependencies."""

    _model_cache: Dict[str, Any] = {}

    def __init__(
        self,
        documents: Optional[Sequence[DocInput]] = None,
        model_name: str = "all-MiniLM-L6-v2",
        use_faiss: bool = True,
    ) -> None:
        self.model_name = model_name
        self.use_faiss = use_faiss
        self.docs: List[Dict[str, Any]] = []
        self.texts: List[str] = []

        # Lazy state initialized only when search needs vector ops.
        self._model: Optional[Any] = None
        self._embeddings: Optional[Any] = None
        self._index_obj: Optional[Any] = None

        if documents:
            self.index(documents)

    @staticmethod
    def _try_import(module_name: str) -> Optional[Any]:
        try:
            return importlib.import_module(module_name)
        except ImportError:  # pragma: no cover
            return None

    @property
    def model(self) -> Optional[Any]:
        """Load sentence-transformers model only on first access."""
        if self._model is not None:
            return self._model

        sentence_transformers = self._try_import("sentence_transformers")
        if sentence_transformers is None:
            return None

        sentence_transformer_cls = getattr(sentence_transformers, "SentenceTransformer", None)
        if sentence_transformer_cls is None:
            return None

        if self.model_name in VectorRetriever._model_cache:
            self._model = VectorRetriever._model_cache[self.model_name]
        else:
            self._model = sentence_transformer_cls(self.model_name)
            VectorRetriever._model_cache[self.model_name] = self._model

        return self._model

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

        # Reset computed vector state; recompute lazily on first search.
        self._embeddings = None
        self._index_obj = None

    def _compute_embeddings(self) -> None:
        if self._embeddings is not None:
            return

        model = self.model
        np = self._try_import("numpy")
        if model is None or np is None:
            return

        embeddings = model.encode(self.texts, show_progress_bar=False)
        self._embeddings = np.array(embeddings, dtype="float32")

    def _ensure_index(self) -> None:
        if not self.use_faiss:
            return

        if self._index_obj is not None:
            return

        if self._embeddings is None:
            return

        faiss = self._try_import("faiss")
        if faiss is None:
            return

        dim = int(self._embeddings.shape[1])
        self._index_obj = faiss.IndexFlatL2(dim)
        self._index_obj.add(self._embeddings)

    def _fallback_search(self, query: str, k: int) -> List[Tuple[int, str, float]]:
        query_terms = set(query.lower().split())
        scored = []
        for i, text in enumerate(self.texts):
            overlap = len(query_terms.intersection(set(text.lower().split())))
            pseudo_distance = 1.0 / (1.0 + float(overlap))
            scored.append((i, text, pseudo_distance))

        scored.sort(key=lambda x: x[2])
        return scored[:k]

    def search(self, query: str, k: int = 5) -> List[Tuple[int, str, float]]:
        if not self.docs:
            return []

        k = max(1, min(k, len(self.docs)))

        model = self.model
        if model is not None:
            self._compute_embeddings()
            self._ensure_index()

            np = self._try_import("numpy")
            if self._index_obj is not None and np is not None:
                q_vec = model.encode([query], show_progress_bar=False)
                q_vec = np.array(q_vec, dtype="float32")
                distances, indices = self._index_obj.search(q_vec, k)
                return [
                    (int(i), self.texts[int(i)], float(distances[0][idx]))
                    for idx, i in enumerate(indices[0])
                    if int(i) >= 0
                ]

        return self._fallback_search(query, k)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return [self.docs[i] for i, _, _ in self.search(query, k=top_k)]

    def clear_cache(self) -> None:
        """Clear shared model cache and local computed state."""
        VectorRetriever._model_cache.clear()
        self._model = None
        self._embeddings = None
        self._index_obj = None
