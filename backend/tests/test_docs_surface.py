"""Superfície pública do app: `/docs`, `/redoc` e `/openapi.json` em produção.

Em `ENVIRONMENT=production` a documentação interativa some (o schema completo da
API é reconhecimento de graça para quem alcançar a porta); em dev ela continua
disponível. `/health` fica aberto nos dois casos porque é o alvo do healthcheck
de orquestração. É o mesmo contrato que os repositórios irmãos
(myown-llm-gateway e evaluation-framework) já cumprem.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main_module


def test_dev_keeps_interactive_docs() -> None:
    """Default (development): /docs e /openapi.json respondem 200."""
    assert main_module.app.docs_url == "/docs"
    assert main_module.app.openapi_url == "/openapi.json"

    client = TestClient(main_module.app)
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_production_hides_interactive_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production: os três endpoints somem (404), /health continua aberto."""
    monkeypatch.setattr(main_module.settings, "environment", "production")

    prod_app = main_module.create_app()
    assert prod_app.docs_url is None
    assert prod_app.redoc_url is None
    assert prod_app.openapi_url is None

    client = TestClient(prod_app)
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    # O healthcheck de orquestração não pode depender do ambiente.
    assert client.get("/health").status_code == 200
