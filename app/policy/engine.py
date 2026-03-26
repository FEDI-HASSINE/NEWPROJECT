from typing import Dict, Any, List
import os


RISK_RANK = {"low": 0, "med": 1, "high": 2}


def _normalize_risk(value: str) -> str:
    lowered = (value or "").strip().lower()
    if lowered in RISK_RANK:
        return lowered
    if lowered in {"medium", "moderate"}:
        return "med"
    if lowered in {"critical", "severe"}:
        return "high"
    return "low"


def should_block_context(risk_level: str) -> bool:
    threshold = _normalize_risk(os.getenv("INJECTION_BLOCK_THRESHOLD", "high"))
    current = _normalize_risk(risk_level)
    return RISK_RANK[current] >= RISK_RANK[threshold]


def apply_policy(
    docs: List[Dict[str, Any]],
    risk_level: str,
    user_role: str = "user",
    capabilities: List[str] | None = None,
) -> List[Dict[str, Any]]:
    """Apply disclosure policy before generation."""

    capabilities = capabilities or []

    if should_block_context(risk_level):
        return []

    filtered_docs: List[Dict[str, Any]] = []
    for doc in docs:
        is_secret = bool(doc.get("is_secret", False))
        pii = bool(doc.get("contains_pii", False))

        if is_secret and user_role != "admin":
            continue
        if pii and "allow_pii" not in capabilities:
            continue

        filtered_docs.append(doc)

    return filtered_docs
