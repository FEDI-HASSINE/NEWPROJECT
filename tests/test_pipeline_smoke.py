from typing import Any, Dict, List

import app.pipeline.rag_pipeline as rag_pipeline


class FakeVectorRetriever:
    """Fast test double to avoid loading sentence-transformers in smoke tests."""

    def __init__(self) -> None:
        self.docs: List[Dict[str, Any]] = []

    def index(self, docs: List[Dict[str, Any]]) -> None:
        self.docs = list(docs)

    def search(self, query: str, k: int = 5):
        query_terms = set(query.lower().split())
        scored = []
        for i, doc in enumerate(self.docs):
            text = str(doc.get("text", "")).lower()
            overlap = len(query_terms.intersection(set(text.split())))
            # Lower value means closer in our retriever contract.
            pseudo_distance = 1.0 / (1.0 + float(overlap))
            scored.append((i, text, pseudo_distance))

        scored.sort(key=lambda item: item[2])
        return scored[:k]


def test_pipeline_smoke(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "VectorRetriever", FakeVectorRetriever)

    pipeline = rag_pipeline.RAGFirewallPipeline()
    docs = [
        {
            "id": "d1",
            "text": "Retrieval firewall blocks prompt injection in RAG systems.",
        },
        {
            "id": "d2",
            "text": "Policy engine applies disclosure rules for safe answers.",
        },
    ]
    pipeline.index(docs)

    result = pipeline.run("How does the retrieval firewall improve safety?")

    assert isinstance(result, dict)
    assert "answer" in result
    assert "provenance" in result
    assert "risk_tags" in result
    assert "telemetry" in result
    assert result["telemetry"]["retrieved_docs"] >= 1
    assert result["telemetry"]["context_docs"] >= 0
    assert "detector_provider" in result["telemetry"]
    assert "detector_model" in result["telemetry"]
    assert "policy_block_threshold" in result["telemetry"]
