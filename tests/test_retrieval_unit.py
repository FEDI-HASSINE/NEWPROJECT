import app.retrieval.vector as vector_mod
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import HybridRetriever


def test_bm25_search_returns_relevant_doc_first():
    docs = [
        {"id": "d1", "text": "quarterly finance report and budget"},
        {"id": "d2", "text": "prompt injection firewall detection rules"},
        {"id": "d3", "text": "travel and logistics planning"},
    ]

    retriever = BM25Retriever(docs)
    results = retriever.search("prompt injection firewall", k=2)

    assert len(results) == 2
    top_index, _, top_score = results[0]
    assert retriever.docs[top_index]["id"] == "d2"
    assert top_score >= 0.0


def test_vector_fallback_search_without_embedding_stack(monkeypatch):
    # Force fallback mode to keep tests fast and deterministic.
    monkeypatch.setattr(vector_mod.VectorRetriever, "_try_import", staticmethod(lambda name: None))

    docs = [
        {"id": "d1", "text": "firewall injection protection"},
        {"id": "d2", "text": "cooking recipe ingredients"},
        {"id": "d3", "text": "policy engine disclosure controls"},
    ]

    retriever = vector_mod.VectorRetriever()
    retriever.index(docs)
    results = retriever.search("firewall injection", k=2)

    assert len(results) == 2
    assert retriever.docs[results[0][0]]["id"] == "d1"

    retrieved_docs = retriever.retrieve("firewall injection", top_k=1)
    assert retrieved_docs[0]["id"] == "d1"


def test_vector_model_cache_reuses_loaded_model(monkeypatch):
    class _DummyModel:
        def __init__(self, model_name):
            self.model_name = model_name

        def encode(self, texts, show_progress_bar=False):
            _ = show_progress_bar
            # Keep deterministic shape; values do not matter for this test.
            return [[float(len(str(t)))] for t in texts]

    class _DummyST:
        SentenceTransformer = _DummyModel

    class _DummyNumpy:
        @staticmethod
        def array(value, dtype=None):
            _ = dtype
            return value

    def _fake_import(name):
        if name == "sentence_transformers":
            return _DummyST
        if name == "numpy":
            return _DummyNumpy
        return None

    monkeypatch.setattr(vector_mod.VectorRetriever, "_try_import", staticmethod(_fake_import))

    r1 = vector_mod.VectorRetriever(model_name="dummy-model", use_faiss=False)
    r2 = vector_mod.VectorRetriever(model_name="dummy-model", use_faiss=False)

    m1 = r1.model
    m2 = r2.model

    assert m1 is not None
    assert m1 is m2

    r1.clear_cache()


def test_hybrid_combines_bm25_and_vector_scores():
    docs = [
        {"id": "d1", "text": "alpha security baseline"},
        {"id": "d2", "text": "alpha alpha alpha policy"},
    ]

    bm25 = BM25Retriever(docs)

    class DummyVectorRetriever:
        def search(self, query, k=5):
            _ = query
            # d1 should be highly favored by vector due to low distance.
            return [
                (0, docs[0]["text"], 0.01),
                (1, docs[1]["text"], 10.0),
            ][:k]

    hybrid = HybridRetriever(bm25, DummyVectorRetriever())
    ranked = hybrid.search("alpha", k=2, bm25_weight=0.1, vector_weight=10.0)

    assert len(ranked) == 2
    assert ranked[0][1]["id"] == "d1"

    retrieved_docs = hybrid.retrieve("alpha", top_k=2)
    assert len(retrieved_docs) == 2


def test_hybrid_normalize_scores_handles_equal_values():
    docs = [{"id": "d1", "text": "alpha"}]
    hybrid = HybridRetriever(docs)

    normalized = hybrid._normalize_scores([2.0, 2.0, 2.0], method="minmax")

    assert normalized == [0.5, 0.5, 0.5]


def test_hybrid_oversampling_merges_disjoint_results():
    docs = [
        {"id": "d1", "text": "alpha"},
        {"id": "d2", "text": "beta"},
        {"id": "d3", "text": "gamma"},
    ]
    bm25 = BM25Retriever(docs)

    def _bm25_search(query, k=5):
        _ = query
        return [(0, "alpha", 10.0), (1, "beta", 9.0)][:k]

    bm25.search = _bm25_search

    class _DummyVector:
        @staticmethod
        def search(query, k=5):
            _ = query
            # Only returns doc index 2; should still appear after fusion.
            return [(2, "gamma", 0.01)][:k]

    hybrid = HybridRetriever(bm25, _DummyVector())
    ranked = hybrid.search("alpha", k=3)

    ranked_ids = [item[1]["id"] for item in ranked]
    assert "d3" in ranked_ids
