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
from app.core.body_limit import MaxBodySizeMiddleware
from app.core.config import settings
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


def create_app() -> FastAPI:
    """Monta a app FastAPI com routers, middleware e superfície pública.

    `ENVIRONMENT` só era lido pela checagem fail-closed da API key (config.py):
    subir com `ENVIRONMENT=production` não mudava mais nada, e `/docs`, `/redoc`
    e `/openapi.json` continuavam públicos. Numa instância de produção isso
    entrega de graça o mapa completo da API — todo endpoint, todo schema, o
    modelo de dados de memórias — para qualquer um que alcance a porta, sem
    precisar da `X-API-Key`. Os dois repositórios irmãos (myown-llm-gateway e
    evaluation-framework) já desligam os três em produção; aqui faltava.

    Em desenvolvimento (`environment != "production"`) os três continuam
    disponíveis — é o que torna `/docs` útil para explorar a API e rodar os
    testes de contrato.
    """
    is_production = settings.environment == "production"
    application = FastAPI(
        title="Study Memory Agent",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        openapi_url=None if is_production else "/openapi.json",
    )

    # Teto de bytes do corpo no nível ASGI (antes do parse): sem ele um POST
    # gigante estoura memória antes de qualquer limite de campo rodar. Fica
    # interno ao RequestContextMiddleware (adicionado depois = mais externo),
    # então o 413 ainda sai com request-id/linha de acesso no log.
    application.add_middleware(
        MaxBodySizeMiddleware, max_bytes=settings.max_request_body_bytes
    )

    # Request-id por request (e linha de acesso com status/duração). Fica FORA
    # do router: vale para /api, /health e o banner `/`. `configure_logging()`
    # no lifespan instala o formato que estampa o id em todas as linhas.
    application.add_middleware(RequestContextMiddleware)

    # Auth (X-API-Key) aplicada às rotas /api de chat e memórias; /health e
    # /api/health ficam abertos para o healthcheck de orquestração.
    application.include_router(chat_router, dependencies=[Depends(require_api_key)])
    application.include_router(memories_router, dependencies=[Depends(require_api_key)])
    application.include_router(health_router)

    @application.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        """Banner simples para confirmar que o serviço está no ar."""
        return {"service": "study-memory-agent", "status": "ok"}

    return application


# `uvicorn app.main:app` (Dockerfile/compose) continua funcionando igual: a app
# é construída uma vez, na importação, com o `environment` do processo.
app = create_app()
