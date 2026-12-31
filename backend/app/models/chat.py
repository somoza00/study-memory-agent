"""Contratos de chat: mensagens e resposta do agente."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Payload de entrada de `POST /api/chat`."""

    message: str = Field(
        ..., min_length=1, max_length=10_000, description="Mensagem do usuário."
    )
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Identificador da sessão de conversa.",
    )
    topic: str | None = Field(
        default=None,
        max_length=120,
        description="Filtra a recuperação de memória para um tópico específico (opcional).",
    )
    model: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Modelo a usar só nesta requisição (ex.: 'gpt-4o-mini', 'llama3.2'), "
            "sobrescrevendo AGENT_MODEL. Vazio = usa o modelo configurado."
        ),
    )

    @field_validator("message")
    @classmethod
    def _reject_blank_message(cls, value: str) -> str:
        """Mensagem só com espaços não gera resposta útil; rejeita (422) antes."""
        if not value.strip():
            raise ValueError("message não pode conter apenas espaços")
        return value

    @field_validator("topic")
    @classmethod
    def _blank_topic_means_no_filter(cls, value: str | None) -> str | None:
        """`topic` vazio/só-espaços = sem filtro (recall em todas as memórias).

        Um `topic: ""` (a UI limpando o tópico ativo, por exemplo) passava pela
        validação — o campo só tem `max_length` — e chegava ao recall como filtro
        `topic == ""`, que não casa com memória nenhuma (a metadata rejeita
        tópico em branco). O desfecho era silencioso e ruim: zero memórias
        injetadas, sem erro, e o agente respondendo sem contexto como se o
        usuário não tivesse estudado nada. `None` é o contrato que o serviço já
        usa para "sem filtro"; a grafia é a mesma normalização (`strip`) que o
        `canonical_topic` aplica ao gravar.
        """
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("model")
    @classmethod
    def _blank_model_means_configured(cls, value: str | None) -> str | None:
        """`model` vazio/só-espaços = usa o `AGENT_MODEL`, não um nome em branco.

        O nome do modelo é enviado ao provedor: uma string vazia (ou com
        espaços) viraria um 400 do upstream em vez do modelo configurado —
        trata como "não informado".
        """
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class ChatResponse(BaseModel):
    """Payload de saída de `POST /api/chat`."""

    response: str = Field(..., description="Resposta gerada pelo agente.")
    memories_used: int = Field(..., ge=0, description="Quantidade de memórias injetadas no prompt.")
    session_id: str = Field(..., description="Eco da sessão da requisição.")