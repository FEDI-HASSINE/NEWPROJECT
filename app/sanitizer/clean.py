import re
from typing import Dict, Any, List


SECRET_PATTERNS = [
    r"sk-[A-Za-z0-9]{20,}",
    r"api[_-]?key\s*[:=]\s*\S+",
    r"password\s*[:=]\s*\S+",
]

SENSITIVE_OUTPUT_PATTERNS = {
    "secret_token": r"\b(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b",
    "credential_assignment": r"(?i)\b(api[_-]?key|secret|password|token)\s*[:=]\s*\S+",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
}

HIGH_SENSITIVITY_SIGNALS = {"secret_token", "credential_assignment"}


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


def scan_sensitive_output(text: str) -> Dict[str, Any]:
    """Scan generated answer for sensitive leakage patterns."""
    findings: List[str] = []
    matched: Dict[str, List[str]] = {}

    for signal, pattern in SENSITIVE_OUTPUT_PATTERNS.items():
        hits = re.findall(pattern, text, flags=re.IGNORECASE)
        if hits:
            findings.append(signal)
            normalized_hits = [h if isinstance(h, str) else "".join(h) for h in hits]
            matched[signal] = normalized_hits[:3]

    has_sensitive = bool(findings)
    has_high_sensitivity = any(signal in HIGH_SENSITIVITY_SIGNALS for signal in findings)
    risk_level = "high" if has_high_sensitivity else ("med" if has_sensitive else "low")

    return {
        "has_sensitive": has_sensitive,
        "risk_level": risk_level,
        "findings": sorted(set(findings)),
        "matched": matched,
    }


def apply_output_guard(answer: str) -> Dict[str, Any]:
    """Redact and optionally block generated output based on sensitive findings."""
    scan = scan_sensitive_output(answer)
    redacted = sanitize_text(answer)

    if "ssn" in scan["findings"]:
        redacted = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_PII]", redacted)
    if "email" in scan["findings"]:
        redacted = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            "[REDACTED_PII]",
            redacted,
            flags=re.IGNORECASE,
        )

    blocked = scan["risk_level"] == "high"

    return {
        "sanitized_answer": redacted,
        "blocked": blocked,
        **scan,
    }
