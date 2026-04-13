from typing import Dict, Any, List
import os

from app.core.logger import security_logger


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
    request_id: str | None = None,
    claims_verified: bool = False,
) -> List[Dict[str, Any]]:
    """Apply disclosure policy before generation."""

    capabilities = capabilities or []

    filtered_docs: List[Dict[str, Any]] = []
    for doc in docs:
        is_secret = bool(doc.get("is_secret", False))
        pii = bool(doc.get("contains_pii", False))
        doc_id = str(doc.get("id", ""))

        # Deny-by-default for sensitive resources unless claims are explicitly verified.
        if (is_secret or pii) and not claims_verified:
            security_logger.log_access_denied(
                user_role=user_role,
                resource_type="secret" if is_secret else "pii",
                doc_id=doc_id,
                request_id=request_id,
            )
            continue

        if is_secret and user_role != "admin":
            security_logger.log_access_denied(
                user_role=user_role,
                resource_type="secret",
                doc_id=doc_id,
                request_id=request_id,
            )
            continue
        if pii and "allow_pii" not in capabilities:
            security_logger.log_access_denied(
                user_role=user_role,
                resource_type="pii",
                doc_id=doc_id,
                request_id=request_id,
            )
            continue

        filtered_docs.append(doc)

    return filtered_docs
