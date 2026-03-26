import importlib
from typing import Any, Dict, Iterable, List, Sequence, Tuple, Union


def _optional_import(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError:  # pragma: no cover
        return None


faiss = _optional_import("faiss")
np = _optional_import("numpy")
sentence_transformers = _optional_import("sentence_transformers")


DocInput = Union[str, Dict[str, Any]]


class VectorRetriever:
    """Embedding retriever using SentenceTransformers + FAISS when available."""

    def __init__(self, documents: Sequence[DocInput] | None = None, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.docs: List[Dict[str, Any]] = []
        self.texts: List[str] = []
        self.embeddings = None
        self.index_obj = None
        sentence_transformer_cls = getattr(sentence_transformers, "SentenceTransformer", None)
        self.model = sentence_transformer_cls(model_name) if sentence_transformer_cls is not None else None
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

        if self.model is None or np is None:
            self.embeddings = None
            self.index_obj = None
            return

        embeddings = self.model.encode(self.texts)
        self.embeddings = np.array(embeddings, dtype="float32")

        if faiss is not None:
            dim = int(self.embeddings.shape[1])
            self.index_obj = faiss.IndexFlatL2(dim)
            self.index_obj.add(self.embeddings)
        else:
            self.index_obj = None

    def search(self, query: str, k: int = 5) -> List[Tuple[int, str, float]]:
        if not self.docs:
            return []

        k = max(1, min(k, len(self.docs)))

        if self.model is not None and np is not None and self.index_obj is not None:
            q_vec = self.model.encode([query])
            q_vec = np.array(q_vec, dtype="float32")
            distances, indices = self.index_obj.search(q_vec, k)
            return [
                (int(i), self.texts[int(i)], float(distances[0][idx]))
                for idx, i in enumerate(indices[0])
                if int(i) >= 0
            ]

        # Fallback if vector stack is unavailable.
        query_terms = set(query.lower().split())
        scored = []
        for i, text in enumerate(self.texts):
            overlap = len(query_terms.intersection(set(text.lower().split())))
            pseudo_distance = 1.0 / (1.0 + float(overlap))
            scored.append((i, text, pseudo_distance))

        scored.sort(key=lambda x: x[2])
        return scored[:k]

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return [self.docs[i] for i, _, _ in self.search(query, k=top_k)]
