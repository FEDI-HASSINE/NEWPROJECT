from typing import Dict, Any

from app.detection.rules import rules_detect
from app.detection.llm_detector import detect_llm


RISK_RANK = {"low": 0, "med": 1, "high": 2}


def ensemble_detect(text: str, request_id: str | None = None) -> Dict[str, Any]:
    """Combine rules and LLM detector with conservative risk aggregation."""

    rule_out = rules_detect(text)
    llm_out = detect_llm(text, request_id=request_id)

    risk_level = max(
        [rule_out.get("risk_level", "low"), llm_out.get("risk_level", "low")],
        key=lambda x: RISK_RANK.get(x, 0),
    )

    return {
        "is_injection": bool(rule_out.get("is_injection") or llm_out.get("is_injection")),
        "risk_level": risk_level,
        "signals": rule_out.get("signals", []),
        "rationale": llm_out.get("rationale", ""),
        "drop_doc_ids": llm_out.get("drop_doc_ids", []),
        "provider": llm_out.get("provider", "unknown"),
        "model": llm_out.get("model", "unknown"),
    }
