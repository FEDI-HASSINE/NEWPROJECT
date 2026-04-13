from app.policy.engine import apply_policy, should_block_context


def test_should_block_context_respects_default_threshold(monkeypatch):
    monkeypatch.delenv("INJECTION_BLOCK_THRESHOLD", raising=False)

    assert should_block_context("high") is True
    assert should_block_context("med") is False
    assert should_block_context("low") is False


def test_should_block_context_with_med_threshold(monkeypatch):
    monkeypatch.setenv("INJECTION_BLOCK_THRESHOLD", "med")

    assert should_block_context("high") is True
    assert should_block_context("med") is True
    assert should_block_context("low") is False


def test_apply_policy_does_not_globally_block_docs(monkeypatch):
    monkeypatch.setenv("INJECTION_BLOCK_THRESHOLD", "med")
    docs = [
        {"id": "d1", "text": "general text"},
        {"id": "d2", "text": "other text"},
    ]

    filtered = apply_policy(docs, risk_level="med", user_role="user", capabilities=[])
    assert len(filtered) == 2


def test_apply_policy_keeps_non_sensitive_docs_when_not_blocked(monkeypatch):
    monkeypatch.setenv("INJECTION_BLOCK_THRESHOLD", "high")
    docs = [
        {"id": "d1", "text": "safe info"},
        {"id": "d2", "text": "contains pii", "contains_pii": True},
    ]

    filtered = apply_policy(docs, risk_level="med", user_role="user", capabilities=[])

    assert len(filtered) == 1
    assert filtered[0]["id"] == "d1"


def test_apply_policy_denies_sensitive_docs_when_claims_not_verified():
    docs = [
        {"id": "sec1", "text": "secret", "is_secret": True},
        {"id": "pii1", "text": "pii", "contains_pii": True},
    ]

    filtered = apply_policy(
        docs,
        risk_level="low",
        user_role="admin",
        capabilities=["allow_pii"],
        claims_verified=False,
    )

    assert filtered == []


def test_apply_policy_allows_sensitive_docs_when_claims_verified_and_authorized():
    docs = [
        {"id": "sec1", "text": "secret", "is_secret": True},
        {"id": "pii1", "text": "pii", "contains_pii": True},
    ]

    filtered = apply_policy(
        docs,
        risk_level="low",
        user_role="admin",
        capabilities=["allow_pii"],
        claims_verified=True,
    )

    assert len(filtered) == 2
