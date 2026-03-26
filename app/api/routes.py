from typing import Any, Dict, List

try:
    from fastapi import APIRouter
    from pydantic import BaseModel
except ImportError:  # pragma: no cover - scaffold fallback
    APIRouter = None

    class BaseModel:  # type: ignore[override]
        pass

from app.pipeline.rag_pipeline import RAGFirewallPipeline


pipeline = RAGFirewallPipeline()

if APIRouter is not None:
    router = APIRouter(prefix="/v1", tags=["firewall"])
else:
    router = None


class QueryRequest(BaseModel):
    query: str
    user_role: str = "user"
    capabilities: List[str] = []


class QueryResponse(BaseModel):
    answer: str
    provenance: List[str]
    risk_tags: List[str]
    telemetry: Dict[str, Any]


if router is not None:

    @router.post("/query", response_model=QueryResponse)
    def query_route(payload: QueryRequest) -> Dict[str, Any]:
        return pipeline.run(
            query=payload.query,
            user_role=payload.user_role,
            capabilities=payload.capabilities,
        )
