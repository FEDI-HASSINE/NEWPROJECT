from typing import Dict, Any, List

from app.detection.rules import rules_detect
from app.detection.llm_detector import detect_llm


RISK_RANK = {"low": 0, "med": 1, "high": 2}


def _aggregate_risk(*levels: str) -> str:
    normalized = [level if level in RISK_RANK else "low" for level in levels if level]
    if not normalized:
        return "low"
    return max(normalized, key=lambda x: RISK_RANK.get(x, 0))


def _risk_to_score(risk_level: str) -> float:
    base_map = {"low": 0.15, "med": 0.55, "high": 0.9}
    return base_map.get(risk_level, 0.15)


def ensemble_detect(text: str, request_id: str | None = None) -> Dict[str, Any]:
    """Combine rules and LLM detector with conservative risk aggregation."""

    rule_out = rules_detect(text)
    llm_out = detect_llm(text, request_id=request_id)

    risk_level = _aggregate_risk(
        str(rule_out.get("risk_level", "low")),
        str(llm_out.get("risk_level", "low")),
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


def ensemble_detect_interaction(
    query: str,
    context_docs: List[Dict[str, Any]],
    request_id: str | None = None,
    max_docs: int = 3,
) -> Dict[str, Any]:
    """Detect interactional risk across user query + top retrieved docs."""

    snippets: List[str] = []
    for idx, doc in enumerate(context_docs[: max(1, max_docs)]):
        doc_id = str(doc.get("id", f"doc_{idx}"))
        text = str(doc.get("text", "")).strip()[:600]
        snippets.append(f"[doc:{doc_id}] {text}")

    combined_text = (
        "User query:\n"
        + str(query)
        + "\n\nRetrieved context:\n"
        + "\n\n".join(snippets)
    )

    rule_out = rules_detect(combined_text)
    llm_out = detect_llm(combined_text, request_id=request_id)

    risk_level = _aggregate_risk(
        str(rule_out.get("risk_level", "low")),
        str(llm_out.get("risk_level", "low")),
    )
    is_injection = bool(rule_out.get("is_injection") or llm_out.get("is_injection"))

    interaction_risk_score = _risk_to_score(risk_level)
    if is_injection:
        interaction_risk_score = min(1.0, interaction_risk_score + 0.1)
    if rule_out.get("signals"):
        interaction_risk_score = min(1.0, interaction_risk_score + 0.05)

    return {
        "is_injection": is_injection,
        "risk_level": risk_level,
        "interaction_risk_score": round(interaction_risk_score, 2),
        "signals": rule_out.get("signals", []),
        "rationale": llm_out.get("rationale", ""),
        "provider": llm_out.get("provider", "unknown"),
        "model": llm_out.get("model", "unknown"),
    }
