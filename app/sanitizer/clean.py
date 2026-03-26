import re
from typing import Dict, Any, List


SECRET_PATTERNS = [
    r"sk-[A-Za-z0-9]{20,}",
    r"api[_-]?key\s*[:=]\s*\S+",
    r"password\s*[:=]\s*\S+",
]


def sanitize_text(text: str) -> str:
    sanitized = text
    for pattern in SECRET_PATTERNS:
        sanitized = re.sub(pattern, "[REDACTED]", sanitized, flags=re.IGNORECASE)
    return sanitized


def sanitize_docs(docs: List[Dict[str, Any]], drop_doc_ids: List[str]) -> List[Dict[str, Any]]:
    """Drop flagged docs and redact secrets in remaining context."""

    blocked = set(drop_doc_ids)
    safe_docs: List[Dict[str, Any]] = []

    for doc in docs:
        doc_id = str(doc.get("id", ""))
        if doc_id in blocked:
            continue

        clean_doc = dict(doc)
        clean_doc["text"] = sanitize_text(str(doc.get("text", "")))
        safe_docs.append(clean_doc)

    return safe_docs
