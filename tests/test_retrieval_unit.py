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
    monkeypatch.setattr(vector_mod, "sentence_transformers", None)
    monkeypatch.setattr(vector_mod, "faiss", None)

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
