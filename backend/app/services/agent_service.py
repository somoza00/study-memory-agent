"""Agente Pydantic AI que injeta memórias recuperadas no prompt.

O agente expõe três tools (`store_memory`, `recall_memory`, `list_topics`)
que operam sobre o `MemoryService` recebido por injeção. Em `chat`, as
memórias relevantes à mensagem são recuperadas antes da chamada e injetadas
no system prompt (instruções); o modelo também pode chamar `recall_memory`
durante a conversa. A instrumentação usa o OTEL nativo do Pydantic AI
(`agent.instrument`), sem LangfuseCallbackHandler.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import date

from openai import AsyncOpenAI
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from app.core.config import Settings, settings
from app.models.memory import MemoryMetadata, MemoryResult
from app.services.memory_service import MemoryService

logger = logging.getLogger(__name__)


class AgentTimeoutError(RuntimeError):
    """O provedor do agente não respondeu dentro de `AGENT_TIMEOUT_SECONDS`.

    Tipado para o router responder 504 (em vez do 502 genérico de "erro
    interno"): provedor que aceita a conexão e trava é indisponibilidade de
    terceiro, não bug do app — e o cliente precisa distinguir "demorou demais"
    de "quebrou".
    """


class ProviderNotConfiguredError(RuntimeError):
    """O provedor do agente não pôde ser inicializado (credencial/endpoint).

    Existe para o router responder um status estruturado (503) em vez do 500 cru
    que acontecia quando a exceção subia na resolução da dependência do FastAPI.
    """


DEFAULT_INSTRUCTIONS = (
    "Você é um assistente de estudos com memória persistente. "
    "Use as memórias do usuário injetadas abaixo como contexto ao responder. "
    "Grave novos aprendizados com store_memory, busque contexto com recall_memory "
    "e descubra tópicos já estudados com list_topics. Antes de criar um tópico novo, "
    "chame list_topics e reutilize o tópico existente que já cubra o assunto — "
    "tópicos duplicados (mesmo assunto com nomes diferentes) poluem a lista do usuário. "
    "Responda sempre em português, de forma clara e direta."
)


@dataclass
class AgentDeps:
    """Dependências entregues ao agente a cada run: memória, sessão e contexto."""

    memory: MemoryService
    session_id: str
    context: list[MemoryResult]
    # Limiar de similaridade do recall (vem de `Settings`, não fixo no código).
    threshold: float = 0.7
    # Filtro de sessão do recall: None = busca em todas as sessões (default).
    session_filter: str | None = None


@dataclass
class ChatResult:
    """Resultado do chat: texto gerado e quantas memórias foram usadas."""

    response: str
    memories_used: int


@dataclass
class StreamEvent:
    """Evento emitido durante o streaming do agente.

    `type` é `"token"` (com `content`) ou `"done"` (com `memories_used`).
    """

    type: str
    content: str = ""
    memories_used: int = 0


class AgentService:
    """Orquestra o agente Pydantic AI sobre o `MemoryService`."""

    def __init__(self, memory_service: MemoryService, config: Settings = settings) -> None:
        self._memory = memory_service
        self._config = config
        self._agent: Agent[AgentDeps, str] | None = None
        # Provedor construído em `_build_agent`: guardado para que o cliente HTTP
        # dele (pool httpx próprio) tenha um dono e possa ser fechado no
        # shutdown — ver `close()`.
        self._provider: OpenAIProvider | None = None
        self._agent_error: Exception | None = None
        try:
            self._agent = self._build_agent()
        except Exception as exc:
            # Credencial ausente/endpoint inválido não pode explodir aqui: esta
            # dependência é resolvida pelo FastAPI ANTES do corpo da rota, então
            # a exceção escapava do try/except do router e virava 500 cru.
            # Guardamos o erro e devolvemos 503 estruturado quando o chat é usado.
            self._agent_error = exc
            logger.error("provedor do agente não pôde ser inicializado: %s", exc)

    def _require_agent(self) -> Agent[AgentDeps, str]:
        """Devolve o agente, ou falha com `ProviderNotConfiguredError`."""
        if self._agent is None:
            raise ProviderNotConfiguredError(str(self._agent_error)) from self._agent_error
        return self._agent

    async def close(self) -> None:
        """Fecha o cliente HTTP do provedor do agente (idempotente, nunca levanta).

        `AgentService` é singleton (`lru_cache` em `api/deps`) e o
        `OpenAIProvider` segura um `AsyncOpenAI` com pool httpx próprio. O
        `EmbeddingService` e o `VectorStore` já eram fechados no shutdown
        (`close_services`), mas este cliente não estava registrado: em cada
        ciclo de vida por app (testes com lifespan, `--reload` do uvicorn)
        sobrava um pool órfão — e no caminho de `OPENAI_EXTRA_HEADERS` o cliente
        era construído à mão aqui dentro, sem nenhuma referência externa para
        fechá-lo.

        Sem provedor (credencial ausente/endpoint inválido: `_agent` e
        `_provider` ficam None) é no-op. A referência é zerada antes do `await`,
        então uma segunda chamada também não faz nada.
        """
        provider, self._provider = self._provider, None
        if provider is None:
            return
        client = getattr(provider, "client", None)
        if client is not None:
            await client.close()

    def _build_provider(self) -> OpenAIProvider:
        """Monta o provider do agente apontando para o endpoint configurado.

        Sem `OPENAI_EXTRA_HEADERS` usa o caminho simples (api_key/base_url). Com
        headers extras (ex.: `x-opencode-session`, exigido pelo OpenCode Go)
        constrói o cliente OpenAI à mão, porque `OpenAIProvider` não expõe
        `default_headers` — só aceita um `AsyncOpenAI` já pronto.
        """
        headers = self._config.openai_extra_headers
        if not headers:
            return OpenAIProvider(
                api_key=self._config.openai_api_key,
                # None preserva o endpoint padrão da OpenAI; um valor aponta o
                # agente para qualquer endpoint OpenAI-compatível (local/self-hosted).
                base_url=self._config.openai_base_url,
            )
        client = AsyncOpenAI(
            # Endpoint compatível pode não exigir chave; o SDK exige uma string
            # não-vazia, então usamos o mesmo placeholder do Pydantic AI.
            api_key=self._config.openai_api_key or "api-key-not-set",
            base_url=self._config.openai_base_url,
            default_headers=headers,
        )
        return OpenAIProvider(openai_client=client)

    def _build_agent(self) -> Agent[AgentDeps, str]:
        """Constrói o agente, registra tools/instruções e ativa o OTEL nativo."""
        provider = self._build_provider()
        # Guardado ANTES de montar o agente: se a construção do `Agent`/`Model`
        # falhar depois disto, o cliente HTTP já existe e continua sendo nosso —
        # `close()` tem de conseguir fechá-lo mesmo no caminho de erro.
        self._provider = provider
        model = OpenAIChatModel(model_name=self._config.agent_model, provider=provider)
        agent = Agent[AgentDeps, str](
            model,
            name="study-memory-agent",
            deps_type=AgentDeps,
            output_type=str,
            instructions=DEFAULT_INSTRUCTIONS,
        )
        agent.instrument = True  # spans OTEL nativos do Pydantic AI → Langfuse

        @agent.instructions
        def inject_memories(ctx: RunContext[AgentDeps]) -> str:
            """Injeta as memórias recuperadas no system prompt."""
            return _format_context(ctx.deps.context)

        @agent.tool
        async def store_memory(
            ctx: RunContext[AgentDeps], text: str, topic: str, source: str
        ) -> str:
            """Registra uma nova memória de estudo no Qdrant."""
            # Reusa a grafia de um tópico existente quando só a caixa difere:
            # o modelo escolhe a string livremente ("FastAPI" vs "fastapi") e
            # tópicos duplicados aparecem separados na sidebar.
            topic = await ctx.deps.memory.canonical_topic(topic)
            metadata = MemoryMetadata(
                topic=topic,
                source=source,
                date=date.today(),
                session_id=ctx.deps.session_id,
            )
            memory_id, persisted = await ctx.deps.memory.store(text, metadata)
            if not persisted:
                return (
                    f"Não foi possível gravar a memória ({memory_id}): "
                    "armazenamento vetorial indisponível"
                )
            return f"Memória gravada com sucesso ({memory_id})."

        @agent.tool
        async def recall_memory(
            ctx: RunContext[AgentDeps],
            query: str,
            limit: int = 5,
            min_score: float | None = None,
            topic: str | None = None,
        ) -> list[dict[str, object]]:
            """Busca memórias relacionadas a `query`, filtradas por `topic` se informado.

            `min_score` vazio usa o limiar configurado (`RECALL_MIN_SCORE` ou o
            default do provedor de embedding).
            """
            limit = max(1, min(int(limit), 20))  # teto p/ controlar tokens do recall
            threshold = ctx.deps.threshold if min_score is None else min_score
            results = await ctx.deps.memory.recall(
                query, limit, threshold, topic, session_id=ctx.deps.session_filter
            )
            return [r.model_dump(mode="json") for r in results]

        @agent.tool
        async def list_topics(ctx: RunContext[AgentDeps]) -> list[str]:
            """Lista os tópicos distintos já estudados pelo usuário."""
            return await ctx.deps.memory.list_topics()

        return agent

    def _recall_session_filter(self, session_id: str) -> str | None:
        """Filtro de sessão do recall: None quando o escopo é "todas as sessões".

        Com escopo por sessão (e o frontend criando uma sessão nova a cada
        reload) o agente não enxergava nada do que o usuário estudou antes — o
        oposto da promessa de memória persistente entre sessões.
        """
        return session_id if self._config.recall_scope == "session" else None

    def _model_for_override(self, model: str | None) -> OpenAIChatModel | None:
        """Modelo do override `model`, no provedor CONFIGURADO (não no default da OpenAI).

        O `model` do request é um NOME de modelo (ver `ChatRequest`: 'gpt-4o-mini',
        'llama3.2') — é o que o README/OpenAPI prometem. Passá-lo como `str` ao
        Pydantic AI fazia `infer_model` interpretá-lo como `provider:model`:
        um nome simples levantava `UserError("Unknown model: ...")` (o router
        transformava em 502 "erro interno") e a forma `openai:gpt-4o-mini`
        construía um provider NOVO a partir do ambiente — ignorando
        `OPENAI_BASE_URL`, `OPENAI_API_KEY` e `OPENAI_EXTRA_HEADERS` configurados.
        Montando o `OpenAIChatModel` com `self._provider`, o override vale só
        para aquela execução e continua falando com o endpoint deste deploy.
        """
        if model is None:
            return None
        if self._provider is None:  # pragma: no cover - _require_agent já levantou
            raise ProviderNotConfiguredError(str(self._agent_error))
        return OpenAIChatModel(model_name=model, provider=self._provider)

    async def chat(
        self,
        message: str,
        session_id: str,
        topic: str | None = None,
        *,
        model: str | None = None,
    ) -> ChatResult:
        """Recupera memórias (opcionalmente de um `topic`) e gera a resposta.

        `model` sobrepõe o `AGENT_MODEL` **só nesta execução** (o Pydantic AI
        aceita override por run); `None` mantém o modelo configurado.
        """
        agent = self._require_agent()
        session_filter = self._recall_session_filter(session_id)
        memories = await self._memory.recall(
            message,
            self._config.recall_limit,
            self._config.recall_score_threshold,
            topic,
            session_id=session_filter,
        )
        deps = AgentDeps(
            memory=self._memory,
            session_id=session_id,
            context=memories,
            threshold=self._config.recall_score_threshold,
            session_filter=session_filter,
        )
        # Teto explícito em volta da chamada: sem isto o único limite era o
        # read timeout do SDK (600s por leitura, 2 retries), então um provedor
        # travado segurava o request — e a UI — por ~30min.
        try:
            async with asyncio.timeout(self._config.agent_timeout_seconds):
                result = await agent.run(
                    message, deps=deps, model=self._model_for_override(model)
                )
        except TimeoutError as exc:
            raise AgentTimeoutError(
                f"o provedor não respondeu em {self._config.agent_timeout_seconds:g}s"
            ) from exc
        return ChatResult(response=str(result.output), memories_used=len(memories))

    async def stream_chat(
        self,
        message: str,
        session_id: str,
        topic: str | None = None,
        *,
        model: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Gera tokens de resposta em streaming (SSE) via `agent.run_stream`.

        Recupera memórias relevantes antes de iniciar o stream (mesmo
        comportamento de `chat`) e emite `StreamEvent` de tipo `token` a cada
        delta de texto, terminando com `done` + `memories_used`. `model`
        funciona como no `chat`: override de uma execução só.
        """
        agent = self._require_agent()
        session_filter = self._recall_session_filter(session_id)
        memories = await self._memory.recall(
            message,
            self._config.recall_limit,
            self._config.recall_score_threshold,
            topic,
            session_id=session_filter,
        )
        deps = AgentDeps(
            memory=self._memory,
            session_id=session_id,
            context=memories,
            threshold=self._config.recall_score_threshold,
            session_filter=session_filter,
        )
        # O teto cobre a chamada E o consumo do stream: o SDK não tem deadline
        # total, só por leitura, e um provedor que manda um token a cada 9min
        # nunca estourava o read timeout (a UI ficava "gerando" para sempre).
        try:
            async with asyncio.timeout(self._config.agent_timeout_seconds):
                async with agent.run_stream(
                    message, deps=deps, model=self._model_for_override(model)
                ) as agent_run:
                    async for delta in agent_run.stream_text(delta=True):
                        yield StreamEvent(type="token", content=delta)
        except TimeoutError as exc:
            raise AgentTimeoutError(
                f"o provedor não respondeu em {self._config.agent_timeout_seconds:g}s"
            ) from exc
        yield StreamEvent(type="done", memories_used=len(memories))


def _format_context(memories: list[MemoryResult]) -> str:
    """Serializa as memórias recuperadas para o system prompt."""
    if not memories:
        return "Nenhuma memória relevante recuperada para esta mensagem."
    lines = [
        f"- [{m.metadata.topic}] {m.text} (source: {m.metadata.source}, date: {m.metadata.date})"
        for m in memories
    ]
    return "## Memórias do usuário (contexto recuperado)\n" + "\n".join(lines)