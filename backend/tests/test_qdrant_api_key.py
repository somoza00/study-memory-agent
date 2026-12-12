"""Contrato do `QDRANT_API_KEY`: config no Settings e credencial no cliente.

O Qdrant deste compose não tinha auth nenhuma: quem alcançasse a porta apagava a
collection inteira (DELETE /collections/...). A chave passou a ser configurável,
mas só funciona se o MESMO valor chegar aos dois lados — ao server
(`QDRANT__SERVICE__API_KEY`, no compose) e ao cliente do backend
(`QDRANT_API_KEY`). Estes testes fixam o lado do backend: o Settings lê a
variável e o `VectorStore` a entrega ao `AsyncQdrantClient` (todos os métodos,
porque a credencial vive no cliente). Sem um Qdrant no ar: o cliente é stub.
"""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.services import vector_store as vector_store_module
from app.services.vector_store import VectorStore


def test_settings_reads_qdrant_api_key(monkeypatch) -> None:
    """`QDRANT_API_KEY` no ambiente chega ao Settings (case-insensitive)."""
    monkeypatch.setenv("QDRANT_API_KEY", "chave-do-qdrant")
    assert Settings(_env_file=None).qdrant_api_key == "chave-do-qdrant"


def test_settings_default_is_empty_meaning_no_auth(monkeypatch) -> None:
    """Sem a variável (clone novo/.env de exemplo vazio) = sem auth, não erro."""
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    assert Settings(_env_file=None).qdrant_api_key == ""


def test_vector_store_passes_api_key_to_client(monkeypatch) -> None:
    """Com a chave definida, o cliente nasce autenticado (api_key no construtor)."""
    captured: dict[str, Any] = {}

    def fake_client(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(vector_store_module, "AsyncQdrantClient", fake_client)

    VectorStore(config=Settings(_env_file=None, qdrant_api_key="segredo"))

    assert captured["api_key"] == "segredo"
    assert captured["host"] == "localhost"  # default do Settings, inalterado
    # O cliente liga TLS sozinho ao ver api_key; o Qdrant do compose é HTTP puro.
    assert captured["https"] is False


def test_vector_store_sends_none_when_key_is_unset(monkeypatch) -> None:
    """Sem chave, `api_key=None` (o Qdrant sem auth continua funcionando)."""
    captured: dict[str, Any] = {}

    def fake_client(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(vector_store_module, "AsyncQdrantClient", fake_client)

    VectorStore(config=Settings(_env_file=None, qdrant_api_key=""))

    assert captured["api_key"] is None


def test_injected_client_is_not_replaced(monkeypatch) -> None:
    """Cliente injetado (testes/DI) continua tendo precedência — nada de I/O."""
    injected = object()

    def fake_client(**_kwargs: Any) -> object:  # pragma: no cover - não deve rodar
        raise AssertionError("não deveria construir um cliente novo")

    monkeypatch.setattr(vector_store_module, "AsyncQdrantClient", fake_client)

    store = VectorStore(client=injected, config=Settings(_env_file=None, qdrant_api_key="x"))

    assert store._client is injected
