"""Testes de `Settings` e da configuração de observabilidade.

O limiar do recall era fixo no código (0.7), calibrado para os embeddings da
OpenAI; com o modelo local (MiniLM) metade dos acertos ficava fora do corte.
Estes testes fixam o contrato: default por provedor, override por env e vazio =
default.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.observability import configure_langfuse_otel


# --- Limiar do recall ---


def test_recall_threshold_defaults_to_openai_value() -> None:
    assert Settings(embedding_provider="openai").recall_score_threshold == 0.7


def test_recall_threshold_defaults_lower_for_local_embeddings() -> None:
    """Modelo local tem scores mais baixos: default precisa ser menor."""
    assert Settings(embedding_provider="local").recall_score_threshold == 0.55


def test_recall_threshold_accepts_env_override(monkeypatch) -> None:
    monkeypatch.setenv("RECALL_MIN_SCORE", "0.42")
    assert Settings(_env_file=None).recall_score_threshold == 0.42


def test_blank_recall_threshold_falls_back_to_provider_default(monkeypatch) -> None:
    """`RECALL_MIN_SCORE=` vazio no .env não quebra a validação: usa o default."""
    monkeypatch.setenv("RECALL_MIN_SCORE", "")
    cfg = Settings(_env_file=None, embedding_provider="local")
    assert cfg.recall_min_score is None
    assert cfg.recall_score_threshold == 0.55


def test_recall_limit_defaults_to_five() -> None:
    assert Settings().recall_limit == 5


# --- Headers extras do provedor ---


def test_blank_extra_headers_fall_back_to_empty_dict(monkeypatch) -> None:
    """`OPENAI_EXTRA_HEADERS=` vazio (como o compose injeta) não pode quebrar o Settings.

    O compose passa `${OPENAI_EXTRA_HEADERS:-}`, ou seja, string vazia quando o
    usuário não define nada — antes isso levantava SettingsError no import e o
    backend subia em crash-loop no `docker compose up` recém-clonado.
    """
    monkeypatch.setenv("OPENAI_EXTRA_HEADERS", "")
    assert Settings(_env_file=None).openai_extra_headers == {}


def test_extra_headers_json_still_parsed(monkeypatch) -> None:
    """Valor JSON continua sendo lido normalmente (a correção só trata o vazio)."""
    monkeypatch.setenv("OPENAI_EXTRA_HEADERS", '{"x-opencode-session": "abc"}')
    assert Settings(_env_file=None).openai_extra_headers == {"x-opencode-session": "abc"}


def test_extra_headers_invalid_json_fails_with_actionable_message(monkeypatch) -> None:
    """JSON inválido continua sendo erro — mas apontando o formato esperado."""
    monkeypatch.setenv("OPENAI_EXTRA_HEADERS", "x-opencode-session=abc")
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)
    assert "OPENAI_EXTRA_HEADERS" in str(excinfo.value)


def test_recall_scope_defaults_to_all_sessions() -> None:
    """Escopo default "all": o frontend gera sessão nova a cada reload, então com
    escopo por sessão o agente esquecia tudo o que o usuário estudou antes."""
    assert Settings().recall_scope == "all"


def test_recall_scope_accepts_session_override(monkeypatch) -> None:
    monkeypatch.setenv("RECALL_SCOPE", "session")
    assert Settings(_env_file=None).recall_scope == "session"


# --- Observabilidade ---


def test_tracing_is_off_by_default() -> None:
    """Sem Langfuse no ar, exportar gera ruído/timeout: default é desligado."""
    assert Settings().langfuse_enabled is False


def test_disabled_tracing_does_not_install_exporter() -> None:
    with patch("app.services.observability.trace.set_tracer_provider") as set_provider:
        configure_langfuse_otel(Settings(langfuse_enabled=False))

    set_provider.assert_not_called()


def test_enabled_tracing_installs_exporter() -> None:
    with patch("app.services.observability.trace.set_tracer_provider") as set_provider:
        configure_langfuse_otel(Settings(langfuse_enabled=True))

    set_provider.assert_called_once()


def test_agent_timeout_defaults_to_two_minutes() -> None:
    """Chat sem teto de tempo ficava pendurado até o read timeout do SDK (600s)."""
    assert Settings(_env_file=None).agent_timeout_seconds == 120.0


def test_agent_timeout_accepts_env_override(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", "45")
    assert Settings(_env_file=None).agent_timeout_seconds == 45


@pytest.mark.parametrize("value", ["0", "-1"])
def test_agent_timeout_must_be_positive(monkeypatch, value: str) -> None:
    """Zero/negativo faria TODA resposta falhar na hora — melhor não subir."""
    monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_agent_timeout_must_be_finite(monkeypatch, value: str) -> None:
    """`nan`/`inf` passavam pelo `value <= 0` (comparação com nan é sempre False).

    `AGENT_TIMEOUT_SECONDS=nan` deixava o app subir e então quebrava TODO chat
    com `ValueError: cannot convert float NaN to integer` dentro do
    `asyncio.wait_for`; `inf` desligava o teto e prendia o request para sempre
    num provedor pendurado. Falhar no boot, apontando a variável, é o contrato
    que o `0`/negativo já tinha.
    """
    monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_embedding_timeout_must_be_finite(monkeypatch, value: str) -> None:
    """Mesmo furo no timeout dos embeddings: `httpx.Timeout(nan/inf)` passava."""
    monkeypatch.setenv("EMBEDDING_TIMEOUT_SECONDS", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.1", "1.5"])
def test_recall_min_score_must_be_finite_and_in_unit_range(monkeypatch, value: str) -> None:
    """O limiar do recall virava 0.0 (`nan`) ou 1.0 (`inf`) no clamp silencioso."""
    monkeypatch.setenv("RECALL_MIN_SCORE", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["0", "0.55", "1"])
def test_recall_min_score_bounds_are_accepted(monkeypatch, value: str) -> None:
    """Os extremos 0 e 1 são limiares válidos (o Query da API aceita ambos)."""
    monkeypatch.setenv("RECALL_MIN_SCORE", value)
    assert Settings(_env_file=None).recall_score_threshold == float(value)


# --- OPENAI_API_KEY vazio: "sem chave", não string vazia ---


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_openai_api_key_means_unset(monkeypatch, blank: str) -> None:
    """`OPENAI_API_KEY=` vazio (o que vem no `.env.example`) vira None."""
    monkeypatch.setenv("OPENAI_API_KEY", blank)
    assert Settings(_env_file=None).openai_api_key is None


def test_blank_openai_key_allows_keyless_local_endpoint(monkeypatch) -> None:
    """Base URL local + chave vazia: o agente sobe com placeholder, não 503.

    Antes a string vazia era passada ao `OpenAIProvider`/`AsyncOpenAI`, que
    levantava `OpenAIError: Missing credentials` na construção do agente —
    deixando o chat 503 mesmo com `OPENAI_BASE_URL` apontando para um
    Ollama/vLLM sem autenticação.
    """
    from unittest.mock import AsyncMock

    from app.services.agent_service import AgentService

    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    cfg = Settings(_env_file=None)

    service = AgentService(memory_service=AsyncMock(), config=cfg)

    assert service._agent_error is None
    assert service._agent is not None
    client = service._agent.model.provider.client  # type: ignore[attr-defined]
    assert str(client.base_url).startswith("http://localhost:11434/v1")


# --- Porta do Qdrant / dimensão do embedding / limite do recall ---


@pytest.mark.parametrize("value", ["0", "65536", "-1"])
def test_invalid_qdrant_port_is_rejected(monkeypatch, value: str) -> None:
    """Porta fora de 1..65535 quebrava toda operação vetorial em runtime (503)."""
    monkeypatch.setenv("QDRANT_PORT", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["6333", "1", "65535"])
def test_valid_qdrant_port_is_accepted(monkeypatch, value: str) -> None:
    monkeypatch.setenv("QDRANT_PORT", value)
    assert Settings(_env_file=None).qdrant_port == int(value)


@pytest.mark.parametrize("var", ["EMBEDDING_DIM", "RECALL_LIMIT"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_non_positive_embedding_dim_and_recall_limit_are_rejected(
    monkeypatch, var: str, value: str
) -> None:
    """`EMBEDDING_DIM<=0` quebrava todo embedding com 502 depois do boot saudável;
    `RECALL_LIMIT<=0` era clampado para 1 em silêncio."""
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("var", ["EMBEDDING_DIM", "RECALL_LIMIT"])
def test_one_is_the_lowest_accepted_embedding_dim_and_recall_limit(
    monkeypatch, var: str
) -> None:
    monkeypatch.setenv(var, "1")
    cfg = Settings(_env_file=None)
    assert getattr(cfg, var.lower()) == 1
