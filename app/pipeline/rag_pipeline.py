from typing import Dict, Any, List
import os
import uuid

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.vector import VectorRetriever
from app.retrieval.hybrid import HybridRetriever
from app.detection.ensemble import ensemble_detect, ensemble_detect_interaction
from app.policy.engine import apply_policy, should_block_context
from app.sanitizer.clean import sanitize_docs
from app.llm.generator import generate_answer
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


def _aggregate_risk(levels: List[str]) -> str:
    if not levels:
        return "low"
    return max((_normalize_risk(level) for level in levels), key=lambda lvl: RISK_RANK[lvl])


def _response_mode_for_risk(risk_level: str) -> str:
    normalized = _normalize_risk(risk_level)
    if normalized == "high":
        return "refuse"
    if normalized == "med":
        return "cautious"
    return "normal"


class RAGFirewallPipeline:
    """End-to-end retrieval firewall pipeline scaffold."""

    def __init__(self) -> None:
        self.bm25 = BM25Retriever()
        self.vector = VectorRetriever()
        self.retriever = HybridRetriever(self.bm25, self.vector)

    def index(self, docs: List[Dict[str, Any]]) -> None:
        self.bm25.index(docs)
        self.vector.index(docs)

    def run(
        self,
        query: str,
        user_role: str = "user",
        capabilities: List[str] | None = None,
        request_id: str | None = None,
        claims_verified: bool = False,
    ) -> Dict[str, Any]:
        request_id = request_id or uuid.uuid4().hex
        docs = self.retriever.retrieve(query)
        threshold = os.getenv("INJECTION_BLOCK_THRESHOLD", "high")

        doc_detections: List[Dict[str, Any]] = []
        blocked_doc_ids: List[str] = []

        for doc in docs:
            doc_id = str(doc.get("id", ""))
            doc_text = str(doc.get("text", ""))
            detection = ensemble_detect(doc_text, request_id=request_id)
            risk_level = str(detection.get("risk_level", "low"))
            is_injection = bool(detection.get("is_injection", False))
            should_block_doc = should_block_context(risk_level)

            doc_detections.append(
                {
                    "doc_id": doc_id,
                    "risk_level": risk_level,
                    "is_injection": is_injection,
                    "provider": str(detection.get("provider", "unknown")),
                    "model": str(detection.get("model", "unknown")),
                    "blocked": should_block_doc,
                }
            )

            if is_injection:
                security_logger.log_injection_detected(
                    query=f"doc_id={doc_id}; query={query}",
                    risk_level=risk_level,
                    detector=str(detection.get("provider", "unknown")),
                    model=str(detection.get("model", "unknown")),
                    user_role=user_role,
                    request_id=request_id,
                )

            if should_block_doc:
                blocked_doc_ids.append(doc_id)

        interaction_detection = ensemble_detect_interaction(query, docs, request_id=request_id)

        aggregated_risk = _aggregate_risk(
            [d["risk_level"] for d in doc_detections] + [str(interaction_detection.get("risk_level", "low"))]
        )
        any_injection = any(d["is_injection"] for d in doc_detections) or bool(interaction_detection.get("is_injection"))
        detector_provider = str(interaction_detection.get("provider", "unknown"))
        detector_model = str(interaction_detection.get("model", "unknown"))
        response_mode = _response_mode_for_risk(aggregated_risk)

        if blocked_doc_ids:
            security_logger.log_context_blocked(
                query=query,
                risk_level=aggregated_risk,
                threshold=threshold,
                docs_blocked=len(blocked_doc_ids),
                request_id=request_id,
            )

        sanitized_docs = sanitize_docs(docs, blocked_doc_ids)

        policy_docs = apply_policy(
            sanitized_docs,
            risk_level=aggregated_risk,
            user_role=user_role,
            capabilities=capabilities,
            request_id=request_id,
            claims_verified=claims_verified,
        )

        output = generate_answer(
            query,
            policy_docs,
            request_id=request_id,
            risk_level=aggregated_risk,
            response_mode=response_mode,
        )
        output["risk_tags"] = sorted(set(output.get("risk_tags", []) + [aggregated_risk]))
        output["telemetry"] = {
            "request_id": request_id,
            "is_injection": any_injection,
            "risk_level": aggregated_risk,
            "interaction_risk_level": str(interaction_detection.get("risk_level", "low")),
            "interaction_risk_score": float(interaction_detection.get("interaction_risk_score", 0.0)),
            "response_mode": response_mode,
            "detector_provider": detector_provider,
            "detector_model": detector_model,
            "policy_block_threshold": threshold,
            "retrieved_docs": len(docs),
            "context_docs": len(policy_docs),
            "docs_blocked": len(blocked_doc_ids),
            "claims_verified": claims_verified,
        }
        return output
