"""Entrypoint da aplicação.

Cria a instância FastAPI, configura a observabilidade (OTEL → Langfuse) no
lifespan e monta os routers de saúde, chat e memórias. A lógica de negócio
vive em api/routers e services; este módulo apenas monta o app.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from app.api.deps import close_services
from app.api.routers.chat import router as chat_router
from app.api.routers.health import router as health_router
from app.api.routers.memories import router as memories_router
from app.core.logging import RequestContextMiddleware, configure_logging
from app.core.security import require_api_key
from app.services.observability import configure_langfuse_otel


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Configura logging (com redação de segredos) e o tracing OTel → Langfuse.

    No shutdown fecha os clientes de rede dos singletons (Qdrant e OpenAI dos
    embeddings): eles são criados uma vez e guardam pool httpx próprio, que sem
    o fechamento explícito só seria liberado quando o processo morresse.
    """
    configure_logging()
    configure_langfuse_otel()
    try:
        yield
    finally:
        await close_services()


app = FastAPI(title="Study Memory Agent", version="0.1.0", lifespan=lifespan)

# Request-id por request (e linha de acesso com status/duração). Fica FORA do
# router: vale para /api, /health e o banner `/`. `configure_logging()` no
# lifespan instala o formato que estampa o id em todas as linhas.
app.add_middleware(RequestContextMiddleware)

# Auth (X-API-Key) aplicada às rotas /api de chat e memórias; /health e
# /api/health ficam abertos para o healthcheck de orquestração.
app.include_router(chat_router, dependencies=[Depends(require_api_key)])
app.include_router(memories_router, dependencies=[Depends(require_api_key)])
app.include_router(health_router)


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    """Banner simples para confirmar que o serviço está no ar."""
    return {"service": "study-memory-agent", "status": "ok"}