"""Wrapper assíncrono sobre o qdrant-client.

Cria a collection sob demanda (idempotente) e expõe upsert/search/delete.
A busca usa `query_points`, a API não-deprecada de similaridade do cliente
Qdrant. Este módulo não implementa graceful degradation — as exceções do
cliente propagam; quem decide degradar é o `memory_service`, que orquestra
esta camada junto com os embeddings.
"""

from __future__ import annotations

import asyncio

from qdrant_client import AsyncQdrantClient
from qdrant_client.conversions import common_types as types
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    Record,
    ScoredPoint,
    VectorParams,
)

from app.core.config import Settings, settings

# Campos de payload usados em filtros (`topic`, `session_id`, `source`) e no
# `facet` das contagens por tópico. Sem índice, o Qdrant varre a collection
# inteira para cada filtro E recusa o `facet` ("No appropriate index for
# faceting"), então estes índices são pré-requisito das duas coisas.
_PAYLOAD_INDEX_FIELDS = ("topic", "session_id", "source")

# Teto do `ping()` — a sonda usada por `/health/ready`, `/api/health` e pelo
# `GET /api/memories/{id}` (para distinguir 404 de 503). Sem ele a chamada fica
# presa no timeout default do httpx (5s), que é EXATAMENTE o `timeout: 5s` do
# healthcheck do compose: um Qdrant que aceita a conexão TCP e depois não
# responde (conexão meio-aberta após troca de WiFi/VPN, host suspenso) fazia o
# Docker matar a sonda por timeout e contar falha, em vez de receber o 503
# "degraded" limpo — e cada probe segurava um slot de request pelos 5s
# inteiros. 2s deixa folga dentro do orçamento do healthcheck e transforma
# "pendurado" em "fora do ar", como o caso de conexão recusada já era.
_PING_TIMEOUT_SECONDS = 2.0


class VectorStore:
    """Operações de baixo nível sobre uma collection Qdrant."""

    def __init__(
        self,
        client: AsyncQdrantClient | None = None,
        config: Settings = settings,
        vector_size: int | None = None,
    ) -> None:
        # `api_key=None` (default quando `QDRANT_API_KEY` está vazio) mantém o
        # Qdrant sem auth do compose local; com a chave definida, TODA chamada
        # (collection_exists, upsert, search, facet, ping) já sai autenticada
        # porque a credencial vive no cliente, não em cada método.
        #
        # `https=False` é OBRIGATÓRIO e explícito: o qdrant-client liga TLS
        # sozinho quando recebe `api_key` (`https = api_key is not None` em
        # qdrant_remote.py). O Qdrant do compose fala HTTP puro na rede interna,
        # então sem isto definir `QDRANT_API_KEY` derrubava todo acesso vetorial
        # com "SSL: WRONG_VERSION_NUMBER" — a chave virava um bug de transporte
        # em vez de autenticação.
        self._client = client or AsyncQdrantClient(
            host=config.qdrant_host,
            port=config.qdrant_port,
            api_key=config.qdrant_api_key or None,
            https=False,
        )
        self._collection = config.qdrant_collection
        # Dimensão vem da config (`EMBEDDING_DIM`): precisa casar com o modelo de
        # embedding escolhido, que pode ser local (384) ou OpenAI (1536).
        self._vector_size = config.embedding_dim if vector_size is None else vector_size
        self._collection_ready = False
        # Serializa a primeira preparação da collection. Sem isto, duas
        # requisições concorrentes no cold start (as duas vendo
        # `_collection_ready == False`) chamavam `create_collection` para a
        # MESMA collection: a segunda levava 409 do Qdrant e a operação dela
        # falhava (502/503 para o cliente) mesmo com o banco vetorial saudável.
        self._ensure_lock = asyncio.Lock()

    async def _ensure_collection(self) -> None:
        """Cria a collection (e os índices de payload) se ainda não existirem.

        Os índices são idempotentes: criar um que já existe é no-op no Qdrant.
        Ficam aqui (e não num passo de migração à parte) porque a collection é
        criada sob demanda por este mesmo wrapper — uma collection antiga, sem
        índices, é reparada na primeira operação após o deploy.

        A preparação roda sob `_ensure_lock` e re-checa a flag lá dentro: só uma
        coroutine executa o `create_collection`/`create_payload_index`, as
        demais esperam e saem pelo fast path. Se a collection já tiver sido
        criada por OUTRO processo/réplica entre o `collection_exists` e o
        `create_collection` (erro esperado, não incidente), o re-check confirma
        que ela existe e seguimos; qualquer outra falha propaga como antes.
        """
        if self._collection_ready:
            return
        async with self._ensure_lock:
            if self._collection_ready:
                return
            if not await self._client.collection_exists(self._collection):
                try:
                    await self._client.create_collection(
                        collection_name=self._collection,
                        vectors_config=VectorParams(
                            size=self._vector_size, distance=Distance.COSINE
                        ),
                    )
                except Exception:
                    try:
                        exists_now = await self._client.collection_exists(self._collection)
                    except Exception:
                        exists_now = False
                    if not exists_now:
                        raise
            for field in _PAYLOAD_INDEX_FIELDS:
                await self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            self._collection_ready = True

    def _invalidate_collection(self) -> None:
        """Zera a flag de collection pronta: a próxima chamada re-verifica e
        recria a collection caso ela tenha sido apagada externamente (wipe/reset
        do Qdrant) ou esteja em indisponibilidade transitória. Self-healing —
        custo só no caminho de erro, não em toda op OK."""
        self._collection_ready = False

    async def upsert(self, id: str, vector: list[float], payload: dict[str, object]) -> None:
        """Insere ou atualiza um ponto na collection."""
        try:
            await self._ensure_collection()
            await self._client.upsert(
                collection_name=self._collection,
                points=[PointStruct(id=id, vector=vector, payload=payload)],
            )
        except Exception:
            self._invalidate_collection()
            raise

    async def search(
        self,
        vector: list[float],
        limit: int,
        min_score: float,
        topic: str | None = None,
        session_id: str | None = None,
        source: str | None = None,
    ) -> list[ScoredPoint]:
        """Retorna os pontos mais similares a `vector`, filtrados pelos campos informados."""
        await self._ensure_collection()
        conditions: list[FieldCondition] = []
        if topic is not None:
            conditions.append(FieldCondition(key="topic", match=MatchValue(value=topic)))
        if session_id is not None:
            conditions.append(
                FieldCondition(key="session_id", match=MatchValue(value=session_id))
            )
        # `source` é um dos campos indexados (`_PAYLOAD_INDEX_FIELDS`) e já era
        # filtrável em `GET /api/memories`, mas não na busca: o endpoint de
        # busca aceitava `?source=` e o FastAPI simplesmente ignorava o
        # parâmetro desconhecido, devolvendo resultados de TODAS as fontes como
        # se o filtro tivesse sido aplicado.
        if source is not None:
            conditions.append(FieldCondition(key="source", match=MatchValue(value=source)))
        query_filter: Filter | None = (
            Filter(must=conditions) if conditions else None  # type: ignore[arg-type]
        )
        try:
            await self._ensure_collection()
            response = await self._client.query_points(
                collection_name=self._collection,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                score_threshold=min_score,
            )
        except Exception:
            self._invalidate_collection()
            raise
        return response.points

    async def delete(self, id: str) -> None:
        """Remove um ponto pelo id."""
        try:
            await self._ensure_collection()
            await self._client.delete(
                collection_name=self._collection,
                points_selector=PointIdsList(points=[id]),
            )
        except Exception:
            self._invalidate_collection()
            raise

    async def get(self, id: str) -> Record | None:
        """Retorna um ponto pelo id, ou `None` se não existir."""
        try:
            await self._ensure_collection()
            points = await self._client.retrieve(
                collection_name=self._collection,
                ids=[id],
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            self._invalidate_collection()
            raise
        return points[0] if points else None

    async def delete_by_session(self, session_id: str) -> None:
        """Remove todos os pontos cujo payload tem `session_id` (filtro)."""
        try:
            await self._ensure_collection()
            await self._client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))]
                    )
                ),
            )
        except Exception:
            self._invalidate_collection()
            raise

    async def delete_by_topic(self, topic: str) -> None:
        """Remove todos os pontos cujo payload tem `topic` (filtro) — apaga o tópico inteiro.

        Deleção idempotente: se o tópico não tiver pontos, nada é removido e nenhum
        erro acontece (o router trata como sucesso).
        """
        try:
            await self._ensure_collection()
            await self._client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="topic", match=MatchValue(value=topic))]
                    )
                ),
            )
        except Exception:
            self._invalidate_collection()
            raise

    async def list_topics(self, limit: int = 50) -> list[str]:
        """Retorna até `limit` tópicos distintos presentes na collection.

        Uma chamada `facet` (índice de payload) em vez de varrer a collection —
        ver `_distinct_values`.
        """
        return await self._distinct_values("topic", limit)

    async def count(
        self, topic: str | None = None, session_id: str | None = None, *, source: str | None = None
    ) -> int:
        """Conta as memórias (filtradas por `topic`/`session_id`/`source`), exato.

        Complementa a listagem paginada por cursor: o cliente sabe o TOTAL de
        memórias que casam com o filtro, não só quantas vieram na página.
        """
        conditions: list[FieldCondition] = []
        if topic is not None:
            conditions.append(FieldCondition(key="topic", match=MatchValue(value=topic)))
        if session_id is not None:
            conditions.append(
                FieldCondition(key="session_id", match=MatchValue(value=session_id))
            )
        if source is not None:
            conditions.append(FieldCondition(key="source", match=MatchValue(value=source)))
        count_filter: Filter | None = (
            Filter(must=conditions) if conditions else None  # type: ignore[arg-type]
        )
        try:
            await self._ensure_collection()
            result = await self._client.count(
                collection_name=self._collection, count_filter=count_filter, exact=True
            )
        except Exception:
            self._invalidate_collection()
            raise
        return int(result.count)

    async def list_sessions(self, limit: int = 50) -> list[str]:
        """Retorna até `limit` sessões distintas presentes na collection.

        Espelha `list_topics` (mesma chamada `facet`, agora sobre `session_id`).
        """
        return await self._distinct_values("session_id", limit)

    async def _distinct_values(self, key: str, limit: int) -> list[str]:
        """Valores distintos de um campo do payload (até `limit`), em UMA chamada.

        O caminho anterior era `scroll` da collection até juntar `limit` valores
        distintos: com 3 tópicos numa collection de 10 mil memórias ele lia os
        10 mil pontos, e `MemoryService.canonical_topic` invalida o cache a cada
        gravação — então CADA `store` pagava esse scan inteiro. O `facet` usa o
        índice de payload (criado em `_ensure_collection`), então o custo é o do
        índice, não o do tamanho da collection.

        Servidor anterior ao 1.12 (ou cliente sem `facet`) não tem a chamada: cai
        no scroll antigo, que continua correto (só custoso).
        """
        await self._ensure_collection()
        try:
            response = await self._client.facet(
                collection_name=self._collection, key=key, limit=limit, exact=True
            )
        except Exception:
            return await self._distinct_values_by_scroll(key, limit)
        return sorted({str(hit.value) for hit in response.hits})

    async def _distinct_values_by_scroll(self, key: str, limit: int) -> list[str]:
        """Fallback sem `facet`: scroll até juntar `limit` valores distintos."""
        values: set[str] = set()
        offset: types.PointId | None = None
        try:
            await self._ensure_collection()
            while len(values) < limit:
                records, next_page = await self._client.scroll(
                    collection_name=self._collection,
                    scroll_filter=None,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    value = (record.payload or {}).get(key)
                    if value:
                        values.add(str(value))
                if next_page is None or not records:
                    break
                offset = next_page
        except Exception:
            self._invalidate_collection()
            raise
        return sorted(values)[:limit]

    async def topic_counts(self, limit: int = 50) -> list[tuple[str, int]]:
        """Contagem exata de memórias por tópico, em UMA chamada (`facet`).

        Antes a sidebar fazia 1 scroll + um `count` por tópico (até 201 round
        trips por requisição). O `facet` do Qdrant devolve valor + contagem de
        um campo do payload numa chamada só. Retorna os `limit` tópicos mais
        usados, em ordem alfabética (a ordem que a sidebar exibe); pontos sem
        `topic` no payload simplesmente não entram no resultado.
        """
        try:
            await self._ensure_collection()
            response = await self._client.facet(
                collection_name=self._collection,
                key="topic",
                limit=limit,
                exact=True,
            )
        except Exception:
            self._invalidate_collection()
            raise
        counts = {str(hit.value): int(hit.count) for hit in response.hits}
        return sorted(counts.items())

    async def count_by_topic(self, topic: str) -> int:
        """Conta as memórias persistidas de um tópico (exato). Self-heal em falha."""
        try:
            await self._ensure_collection()
            result = await self._client.count(
                collection_name=self._collection,
                count_filter=Filter(
                    must=[FieldCondition(key="topic", match=MatchValue(value=topic))]
                ),
                exact=True,
            )
        except Exception:
            self._invalidate_collection()
            raise
        return int(result.count)

    async def rename_topic(self, topic: str, name: str) -> int:
        """Renomeia `topic` para `name` em todos os pontos que o usam.

        Devolve quantas memórias foram renomeadas (0 se o tópico não existe).
        `set_payload` por filtro é uma única chamada no servidor: não há
        read-modify-write ponto a ponto (e o vetor não é tocado — só o payload).
        """
        try:
            await self._ensure_collection()
            total = await self.count_by_topic(topic)
            if total == 0:
                return 0
            await self._client.set_payload(
                collection_name=self._collection,
                payload={"topic": name},
                points=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="topic", match=MatchValue(value=topic))]
                    )
                ),
            )
        except Exception:
            self._invalidate_collection()
            raise
        return total

    async def list(
        self,
        limit: int,
        topic: str | None = None,
        session_id: str | None = None,
        cursor: str | None = None,
        *,
        source: str | None = None,
    ) -> tuple[list[Record], str | None]:
        """Lista memórias (filtradas por `topic`/`session_id`/`source`), até `limit`, a partir
        do `cursor` opaco da página anterior.

        Devolve `(registros, próximo_cursor)`. O cursor é o `next_page_offset` do
        Qdrant (um PointId), NÃO um número "pular N": o `scroll` pagina por cursor,
        não por skip inteiro.
        """
        conditions = []
        if topic is not None:
            conditions.append(FieldCondition(key="topic", match=MatchValue(value=topic)))
        if session_id is not None:
            conditions.append(
                FieldCondition(key="session_id", match=MatchValue(value=session_id))
            )
        if source is not None:
            conditions.append(FieldCondition(key="source", match=MatchValue(value=source)))
        # `Filter.must` é tipado como lista invariante no qdrant-client; o literal
        # inline funciona, mas construção incremental exige ignore (quirk do cliente).
        scroll_filter: Filter | None = (
            Filter(must=conditions) if conditions else None  # type: ignore[arg-type]
        )
        try:
            await self._ensure_collection()
            records, next_page = await self._client.scroll(
                collection_name=self._collection,
                scroll_filter=scroll_filter,
                limit=limit,
                offset=cursor,
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            self._invalidate_collection()
            raise
        return records, (str(next_page) if next_page is not None else None)

    async def ping(self) -> bool:
        """Retorna `True` se o Qdrant responder; `False` em qualquer erro (não levanta).

        Limitado por `_PING_TIMEOUT_SECONDS`: uma conexão que aceita o TCP e não
        responde conta como indisponível dentro do orçamento do healthcheck do
        compose, em vez de prender a sonda de readiness.
        """
        try:
            await asyncio.wait_for(self._client.get_collections(), _PING_TIMEOUT_SECONDS)
            return True
        except Exception:
            return False

    async def close(self) -> None:
        """Fecha o cliente Qdrant (pool httpx) no shutdown da aplicação.

        O `AsyncQdrantClient` mantém um pool de conexões próprio; sem o close
        explícito ele só é liberado quando o processo morre — e, em qualquer
        ciclo de vida de app (testes com lifespan por caso, reload do uvicorn),
        fica um pool órfão por instância. Idempotente.
        """
        await self._client.close()
