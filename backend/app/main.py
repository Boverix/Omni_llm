"""FastAPI entrypoint. Personal single-user deployment; optional bearer token."""
from __future__ import annotations

import hmac
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.orchestrator import run_chat
from app.providers.base import Provider, ProviderError
from app.providers.registry import build_providers
from app.schemas import ChatRequest, ChatResponse

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
STATIC = Path(__file__).parent / "static"


def create_app(providers: dict[str, Provider] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.providers is None:
            app.state.client = httpx.AsyncClient()
            app.state.providers = build_providers(client=app.state.client)
        yield
        if getattr(app.state, "client", None):
            await app.state.client.aclose()

    app = FastAPI(title="Multi-LLM Intelligence Engine", version="0.1.0", lifespan=lifespan)
    app.state.providers = providers

    def auth(authorization: str | None = Header(default=None)) -> None:
        token = os.environ.get("APP_TOKEN", "")
        if not token:
            return  # no token configured: intended for localhost use only
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied, token):
            raise HTTPException(401, "invalid or missing token")

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "providers": len(app.state.providers or {})}

    @app.get("/api/providers", dependencies=[Depends(auth)])
    async def list_providers():
        return [
            {"name": p.name, "model": p.model, "privacy": p.privacy, **p.health.snapshot()}
            for p in app.state.providers.values()
        ]

    @app.get("/api/providers/{name}/models", dependencies=[Depends(auth)])
    async def provider_models(name: str):
        p = app.state.providers.get(name)
        if p is None:
            raise HTTPException(404, "provider not configured")
        try:
            return {"provider": name, "models": await p.list_models()}
        except ProviderError as e:
            raise HTTPException(502, f"{e.kind}: {e}")

    @app.post("/api/chat", response_model=ChatResponse, dependencies=[Depends(auth)])
    async def chat(req: ChatRequest):
        if not app.state.providers:
            raise HTTPException(503, "no providers configured - see .env.example")
        return await run_chat(req, app.state.providers)

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.get("/", include_in_schema=False)
        async def index():
            return FileResponse(STATIC / "index.html")

    return app


app = create_app()
