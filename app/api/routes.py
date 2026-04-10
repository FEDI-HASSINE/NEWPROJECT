from typing import Any, Dict, List
import uuid

try:
    from fastapi import APIRouter, HTTPException, Request
    from pydantic import BaseModel
except ImportError:  # pragma: no cover - scaffold fallback
    APIRouter = None
    HTTPException = None
    Request = None

    class BaseModel:  # type: ignore[override]
        pass

from app.pipeline.rag_pipeline import RAGFirewallPipeline
from app.api.middleware import rate_limiter, validate_role


pipeline = RAGFirewallPipeline()

if APIRouter is not None:
    router = APIRouter(prefix="/v1", tags=["firewall"])
else:
    router = None


class QueryRequest(BaseModel):
    query: str
    user_role: str = "user"
    capabilities: List[str] = []
    user_id: str | None = None


class QueryResponse(BaseModel):
    answer: str
    provenance: List[str]
    risk_tags: List[str]
    telemetry: Dict[str, Any]


if router is not None:

    @router.post("/query", response_model=QueryResponse)
    def query_route(request: Request, payload: QueryRequest) -> Dict[str, Any]:
        request_id = uuid.uuid4().hex

        role_valid, role_error = validate_role(payload.user_role)
        if not role_valid:
            raise HTTPException(status_code=400, detail=role_error)

        client_ip = request.client.host if request.client else None
        allowed, retry_after = rate_limiter.is_allowed(client_ip=client_ip, user_id=payload.user_id)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )

        return pipeline.run(
            query=payload.query,
            user_role=payload.user_role,
            capabilities=payload.capabilities,
            request_id=request_id,
        )
