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


def test_apply_policy_blocks_all_docs_when_threshold_reached(monkeypatch):
    monkeypatch.setenv("INJECTION_BLOCK_THRESHOLD", "med")
    docs = [
        {"id": "d1", "text": "general text"},
        {"id": "d2", "text": "other text"},
    ]

    filtered = apply_policy(docs, risk_level="med", user_role="user", capabilities=[])
    assert filtered == []


def test_apply_policy_keeps_non_sensitive_docs_when_not_blocked(monkeypatch):
    monkeypatch.setenv("INJECTION_BLOCK_THRESHOLD", "high")
    docs = [
        {"id": "d1", "text": "safe info"},
        {"id": "d2", "text": "contains pii", "contains_pii": True},
    ]

    filtered = apply_policy(docs, risk_level="med", user_role="user", capabilities=[])

    assert len(filtered) == 1
    assert filtered[0]["id"] == "d1"
