"""Backpressure do stream SSE: fila com teto entre o agente e o consumidor.

Sem teto (`asyncio.Queue()` ilimitada) o produtor empurrava cada token sem
esperar: com o modelo rápido e o cliente lento, os tokens se acumulavam na
memória do processo (proporcional a tudo o que o cliente ainda não leu). Estes
testes exercitam o gerador DIRETO (sem ASGI), porque o TestClient drena o corpo
inteiro imediatamente — o consumidor lento só existe fora dele.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from typing import cast

import pytest

from app.api.routers import chat as chat_router
from app.models.chat import ChatRequest
from app.services.agent_service import StreamEvent


class _ManyTokensAgent:
    """Agente falso que produz `total` tokens o mais rápido possível."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.produced = 0

    async def stream_chat(
        self,
        message: str,
        session_id: str,
        topic: str | None = None,
        *,
        model: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        del message, session_id, topic, model
        for index in range(self.total):
            self.produced += 1
            yield StreamEvent(type="token", content=f"t{index}")
        yield StreamEvent(type="done", memories_used=0)


async def _open_stream(agent: _ManyTokensAgent) -> AsyncGenerator[str, None]:
    """Abre o stream direto (sem ASGI) e devolve o iterador de chunks SSE."""
    response = await chat_router.chat_stream(
        ChatRequest(message="oi", session_id="s1"),
        cast("object", agent),  # type: ignore[arg-type]
    )
    return cast("AsyncGenerator[str, None]", response.body_iterator)


def test_sse_queue_has_a_hard_ceiling() -> None:
    """A fila do stream tem `maxsize` (não é o buffer ilimitado anterior)."""
    assert chat_router._SSE_QUEUE_MAXSIZE > 0


async def test_slow_consumer_applies_backpressure() -> None:
    """Consumidor lento para o produtor: ele NÃO roda a fila inteira na frente."""
    total = 500
    agent = _ManyTokensAgent(total)
    generator = await _open_stream(agent)

    first = await generator.__anext__()
    assert '"type": "token"' in first

    # Consumidor "travado" (cliente em rede ruim): o produtor só pode encher o
    # teto da fila e então bloquear. Sem o teto ele produzia os 500 na hora.
    await asyncio.sleep(0.05)
    ceiling = chat_router._SSE_QUEUE_MAXSIZE
    assert agent.produced <= ceiling + 2, (
        f"produtor rodou {agent.produced} eventos com a fila limitada a {ceiling}"
    )
    assert agent.produced < total

    # Drenar o resto não perde nada: o teto segura o produtor, não descarta dados.
    delivered_tokens = 1
    async for chunk in generator:
        if '"type": "token"' in chunk:
            delivered_tokens += 1

    assert delivered_tokens == total
    assert agent.produced == total


async def test_client_disconnect_does_not_hang_the_producer() -> None:
    """Fechar o stream com a fila cheia não deixa a task do agente pendurada."""
    agent = _ManyTokensAgent(500)
    generator = await _open_stream(agent)
    await generator.__anext__()
    await asyncio.sleep(0.05)

    await generator.aclose()

    # Nenhuma task pendente sobrando: a do agente foi cancelada e terminou.
    pending: list[asyncio.Task[object]] = []
    for _ in range(20):
        pending = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        if not pending:
            break
        await asyncio.sleep(0.01)
    assert pending == []


@pytest.mark.parametrize("total", [1, chat_router._SSE_QUEUE_MAXSIZE])
async def test_stream_under_the_ceiling_keeps_every_event(total: int) -> None:
    """Abaixo (e no limite) do teto, o stream entrega tudo, na ordem."""
    agent = _ManyTokensAgent(total)
    generator = await _open_stream(agent)
    chunks = [chunk async for chunk in generator]

    tokens = [chunk for chunk in chunks if '"type": "token"' in chunk]
    assert len(tokens) == total
    assert tokens[0].endswith("t0\"}\n\n")
    assert '"type": "done"' in chunks[-1]
