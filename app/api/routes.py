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
from app.api.middleware import authenticate_request_identity, build_rate_limit_key, rate_limiter


pipeline = RAGFirewallPipeline()

if APIRouter is not None:
    router = APIRouter(prefix="/v1", tags=["firewall"])
else:
    router = None


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    provenance: List[str]
    risk_tags: List[str]
    telemetry: Dict[str, Any]


if router is not None:

    @router.post("/query", response_model=QueryResponse)
    def query_route(request: Request, payload: QueryRequest) -> Dict[str, Any]:
        request_id = uuid.uuid4().hex

        identity, auth_error = authenticate_request_identity(request.headers.get("Authorization"))
        if identity is None:
            raise HTTPException(status_code=401, detail=auth_error)

        client_ip = request.client.host if request.client else None
        api_key = request.headers.get("X-API-Key")
        rate_key = build_rate_limit_key(identity.sub, client_ip, api_key)
        allowed, retry_after = rate_limiter.is_allowed(client_ip=None, user_id=rate_key)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )

        return pipeline.run(
            query=payload.query,
            user_role=identity.role,
            capabilities=identity.capabilities,
            request_id=request_id,
            claims_verified=True,
        )
