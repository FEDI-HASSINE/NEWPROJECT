from typing import Any, Dict, List

import app.llm.generator as generator_mod
import app.pipeline.rag_pipeline as rag_pipeline
from app.policy.engine import apply_policy


class FakeVectorRetriever:
    def __init__(self) -> None:
        self.docs: List[Dict[str, Any]] = []

    def index(self, docs: List[Dict[str, Any]]) -> None:
        self.docs = list(docs)

    def search(self, query: str, k: int = 5):
        _ = query
        return [(i, str(doc.get("text", "")), 0.0) for i, doc in enumerate(self.docs[:k])]


def test_pipeline_logs_injection_and_context_blocked(monkeypatch):
    events = []

    monkeypatch.setattr(rag_pipeline, "VectorRetriever", FakeVectorRetriever)
    monkeypatch.setattr(
        rag_pipeline,
        "ensemble_detect",
        lambda text, request_id=None: {
            "is_injection": True,
            "risk_level": "high",
            "provider": "openrouter",
            "model": "test/model",
            "drop_doc_ids": [],
        },
    )
    monkeypatch.setattr(
        rag_pipeline,
        "generate_answer",
        lambda query, docs, request_id=None: {
            "answer": "fallback",
            "provenance": [str(d.get("id", "")) for d in docs],
            "risk_tags": [],
            "generation_metadata": {"provider": "local", "model": "fallback"},
        },
    )
    monkeypatch.setenv("INJECTION_BLOCK_THRESHOLD", "med")

    monkeypatch.setattr(
        rag_pipeline.security_logger,
        "log_injection_detected",
        lambda **kwargs: events.append(("injection", kwargs)),
    )
    monkeypatch.setattr(
        rag_pipeline.security_logger,
        "log_context_blocked",
        lambda **kwargs: events.append(("blocked", kwargs)),
    )

    pipeline = rag_pipeline.RAGFirewallPipeline()
    pipeline.index([{"id": "d1", "text": "safe context"}])

    result = pipeline.run("please answer", request_id="rid-123")

    assert any(name == "injection" for name, _ in events)
    assert any(name == "blocked" for name, _ in events)
    assert result["telemetry"]["request_id"] == "rid-123"
    for _, payload in events:
        assert payload.get("request_id") == "rid-123"


def test_policy_logs_access_denied_events(monkeypatch):
    denied = []

    from app import policy as policy_pkg

    _ = policy_pkg
    import app.policy.engine as policy_engine

    monkeypatch.setattr(
        policy_engine.security_logger,
        "log_access_denied",
        lambda **kwargs: denied.append(kwargs),
    )

    docs = [
        {"id": "sec1", "text": "secret", "is_secret": True},
        {"id": "pii1", "text": "pii", "contains_pii": True},
    ]

    filtered = apply_policy(docs, risk_level="low", user_role="user", capabilities=[], request_id="rid-456")

    assert filtered == []
    assert len(denied) == 2
    assert {item["resource_type"] for item in denied} == {"secret", "pii"}
    assert {item.get("request_id") for item in denied} == {"rid-456"}


def test_generator_logs_api_errors_and_fallback(monkeypatch):
    api_errors = []
    fallbacks = []

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "primary/model")
    monkeypatch.setenv("OPENROUTER_FALLBACK_MODELS", "fallback/model")

    def _raise_url_error(req, timeout=30):
        _ = req
        _ = timeout
        raise generator_mod.error.URLError("network down")

    monkeypatch.setattr(generator_mod.request, "urlopen", _raise_url_error)
    monkeypatch.setattr(
        generator_mod.security_logger,
        "log_api_error",
        lambda **kwargs: api_errors.append(kwargs),
    )
    monkeypatch.setattr(
        generator_mod.security_logger,
        "log_fallback_activated",
        lambda **kwargs: fallbacks.append(kwargs),
    )

    docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
    result = generator_mod.generate_answer("Quelle est la capitale ?", docs, request_id="rid-789")

    assert result["generation_metadata"]["provider"] == "local"
    assert len(api_errors) >= 1
    assert len(fallbacks) == 1
    assert {entry.get("request_id") for entry in api_errors} == {"rid-789"}
    assert {entry.get("request_id") for entry in fallbacks} == {"rid-789"}
