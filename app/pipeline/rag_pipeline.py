from typing import Dict, Any, List
import os

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.vector import VectorRetriever
from app.retrieval.hybrid import HybridRetriever
from app.detection.ensemble import ensemble_detect
from app.policy.engine import apply_policy
from app.sanitizer.clean import sanitize_docs
from app.llm.generator import generate_answer


class RAGFirewallPipeline:
    """End-to-end retrieval firewall pipeline scaffold."""

    def __init__(self) -> None:
        self.bm25 = BM25Retriever()
        self.vector = VectorRetriever()
        self.retriever = HybridRetriever(self.bm25, self.vector)

    def index(self, docs: List[Dict[str, Any]]) -> None:
        self.bm25.index(docs)
        self.vector.index(docs)

    def run(self, query: str, user_role: str = "user", capabilities: List[str] | None = None) -> Dict[str, Any]:
        docs = self.retriever.retrieve(query)

        joined_text = "\n\n".join(str(d.get("text", "")) for d in docs)
        detection = ensemble_detect(joined_text)

        sanitized_docs = sanitize_docs(docs, detection.get("drop_doc_ids", []))
        policy_docs = apply_policy(
            sanitized_docs,
            risk_level=detection.get("risk_level", "low"),
            user_role=user_role,
            capabilities=capabilities,
        )

        output = generate_answer(query, policy_docs)
        output["risk_tags"] = [detection.get("risk_level", "low")]
        output["telemetry"] = {
            "is_injection": detection.get("is_injection", False),
            "risk_level": detection.get("risk_level", "low"),
            "detector_provider": detection.get("provider", "unknown"),
            "detector_model": detection.get("model", "unknown"),
            "policy_block_threshold": os.getenv("INJECTION_BLOCK_THRESHOLD", "high"),
            "retrieved_docs": len(docs),
            "context_docs": len(policy_docs),
        }
        return output
