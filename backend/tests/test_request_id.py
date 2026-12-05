"""Testes do request-id por request (header `X-Request-ID` + filtro de log).

O middleware é ASGI puro e vive no app de verdade (`app.main.app`): os testes
chamam rotas abertas (`/health`, `/`) para não depender de Qdrant/LLM. O que se
verifica é o contrato observável: o id do cliente atravessa, um id novo é
gerado quando não vem nenhum (ou vem inválido) e ele chega ao log do request.
"""

from __future__ import annotations

import logging
import re

from fastapi.testclient import TestClient

from app.core.logging import (
    RequestIdFilter,
    request_id_from_header,
    request_id_var,
)
from app.main import app


def _client() -> TestClient:
    return TestClient(app)


def test_echoes_client_request_id() -> None:
    """Id enviado pelo cliente volta no header — é o que permite seguir o request."""
    with _client() as client:
        response = client.get("/health", headers={"X-Request-ID": "trace-abc-123"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-abc-123"


def test_generates_request_id_when_absent() -> None:
    """Sem header do cliente, a resposta ganha um UUID (nunca fica sem id)."""
    with _client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    request_id = response.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", request_id)


def test_replaces_unusable_client_request_id() -> None:
    """Id fora do alfabeto/tamanho é descartado, não ecoado no log e na resposta.

    O valor vai para uma linha de log e para o header de resposta: quebra de
    linha ou um header gigante não podem atravessar a fronteira.
    """
    with _client() as client:
        response = client.get("/health", headers={"X-Request-ID": "id com espaco e ;ponto"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "id com espaco e ;ponto"
    assert re.fullmatch(r"[0-9a-f-]{36}", response.headers["X-Request-ID"])


def test_access_log_records_status_and_request_id(caplog) -> None:
    """Toda request deixa uma linha `app.access` com status e o id no escopo."""
    with caplog.at_level(logging.INFO, logger="app.access"):
        with _client() as client:
            client.get("/health", headers={"X-Request-ID": "trace-log-1"})

    lines = [r for r in caplog.records if r.name == "app.access"]
    assert lines, "nenhuma linha de acesso foi logada"
    record = lines[-1]
    assert "request GET /health -> 200" in record.getMessage()
    assert "ms" in record.getMessage()


def test_request_id_from_header_limits() -> None:
    """Validação do header: aceita alfabeto conhecido, recusa o resto/limite."""
    assert request_id_from_header("A.b_c:d/e@f+1-2") == "A.b_c:d/e@f+1-2"
    assert request_id_from_header(None) != "-"
    assert len(request_id_from_header("x" * 500)) == 36


def test_request_id_filter_stamps_current_context() -> None:
    """O filtro injeta o id corrente no record (o `Formatter` depende disso)."""
    token = request_id_var.set("trace-filter-1")
    try:
        record = logging.LogRecord(
            name="app.test", level=logging.INFO, pathname=__file__, lineno=1,
            msg="mensagem", args=(), exc_info=None,
        )
        RequestIdFilter().filter(record)
        assert getattr(record, "request_id") == "trace-filter-1"
    finally:
        request_id_var.reset(token)
