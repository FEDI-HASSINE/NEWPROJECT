try:
    from fastapi import FastAPI
except ImportError:  # pragma: no cover - scaffold fallback
    FastAPI = None

from app.api.routes import router


if FastAPI is not None:
    app = FastAPI(title="Retrieval Firewall API", version="0.1.0")
    if router is not None:
        app.include_router(router)
else:
    app = None
