"""Testes do MaxBodySizeMiddleware — corte por bytes no nível ASGI, antes do parse."""

from __future__ import annotations

from collections.abc import AsyncIterator

from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

import app.main as main_module
from app.core.body_limit import MaxBodySizeMiddleware


async def _echo(request: Request) -> JSONResponse:
    body = await request.body()
    return JSONResponse({"len": len(body)})


def _build_app(max_bytes: int) -> Starlette:
    return Starlette(
        routes=[Route("/echo", _echo, methods=["POST"])],
        middleware=[Middleware(MaxBodySizeMiddleware, max_bytes=max_bytes)],
    )


async def test_allows_body_within_limit() -> None:
    app = _build_app(max_bytes=1_000)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/echo", content=b"x" * 10)
    assert response.status_code == 200
    assert response.json() == {"len": 10}


async def test_rejects_oversized_body_via_content_length() -> None:
    """Body com Content-Length acima do limite é cortado sem nem ser lido."""
    app = _build_app(max_bytes=10)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/echo", content=b"x" * 100)
    assert response.status_code == 413
    assert response.json()["detail"] == "payload muito grande"


async def test_rejects_oversized_chunked_body_without_content_length() -> None:
    """Sem Content-Length (chunked), o corte vem da contagem durante o streaming."""

    async def body_gen() -> AsyncIterator[bytes]:
        yield b"x" * 5
        yield b"x" * 5
        yield b"x" * 5  # total 15 > max_bytes=10

    app = _build_app(max_bytes=10)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/echo", content=body_gen())
    assert response.status_code == 413


async def test_app_wires_the_configured_body_limit(monkeypatch) -> None:
    """`create_app` instala o middleware com o teto do `Settings` (413 antes da rota)."""
    monkeypatch.setattr(main_module.settings, "max_request_body_bytes", 10)
    app = main_module.create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/chat", content=b"x" * 100)
    assert response.status_code == 413
