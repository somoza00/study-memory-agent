"""Router de memórias: listagem, tópicos e remoção.

Expõe:
- `GET    /api/memories?topic=&limit=&cursor=` → lista memórias (filtros + paginação por cursor)
- `GET    /api/topics`                    → tópicos distintos existentes
- `GET    /api/sessions`                  → sessões de conversa distintas existentes
- `PATCH  /api/topics`                    → renomeia um tópico (renomear da sidebar)
- `DELETE /api/topics?topic=`             → remove todas as memórias de um tópico
- `DELETE /api/memories/{id}`            → remove uma memória pelo id
- `PATCH  /api/memories/{id}`            → edita o texto de uma memória
"""

from __future__ import annotations

import logging
import uuid
from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import JSONResponse
from openai import OpenAIError

from app.api.deps import get_memory_service, get_vector_store
from app.core.config import settings
from app.models.memory import (
    MemoryCreate,
    MemoryCreated,
    MemoryMetadata,
    MemoryResult,
    MemoryUpdate,
    StoredMemory,
    TopicCount,
    TopicRename,
    TopicRenamed,
)
from app.services.memory_service import (
    MemoryService,
    RenameTopicStatus,
    UpdateMemoryStatus,
)
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["memories"])


@router.post("/memories", status_code=status.HTTP_201_CREATED, response_model=MemoryCreated)
async def create_memory(
    payload: MemoryCreate,
    memory: MemoryService = Depends(get_memory_service),
) -> MemoryCreated:
    """Cria (armazena) uma memória manualmente, além de via agente."""
    try:
        # Reusa a grafia de um tópico existente quando só a caixa difere (mesmo
        # motivo do caminho do agente: "FastAPI" e "fastapi" duplicavam na sidebar).
        topic = await memory.canonical_topic(payload.topic)
        metadata = MemoryMetadata(
            topic=topic,
            source=payload.source,
            date=date.today(),
            session_id=payload.session_id,
        )
        memory_id, persisted = await memory.store(payload.text, metadata)
    except OpenAIError as exc:
        # Espelha o /api/chat: falha de embedding (OpenAI) vira 502, não 500 cru
        # (regra do AGENTS.md: nunca 500).
        raise HTTPException(
            status_code=502, detail=f"Falha ao gerar embedding: {exc}"
        ) from exc
    except Exception as exc:
        # Espelha o /api/chat: erro não-OpenAI também vira 502 estruturado,
        # nunca 500 cru (regra do AGENTS.md). Inclui a resolução do tópico, que
        # roda antes do embedding — nada aqui pode escapar como 500.
        logger.exception("POST /api/memories falhou com erro não-OpenAI")
        raise HTTPException(status_code=502, detail=f"Erro interno: {exc}") from exc
    return MemoryCreated(id=memory_id, persisted=persisted, metadata=metadata)


@router.get("/memories", response_model=list[StoredMemory])
async def list_memories(
    topic: str | None = Query(
        default=None, max_length=120, description="Filtra memórias por tópico."
    ),
    session_id: str | None = Query(
        default=None, max_length=200, description="Filtra memórias por sessão de conversa."
    ),
    source: str | None = Query(
        default=None, max_length=200, description="Filtra memórias por fonte (source)."
    ),
    limit: int = Query(default=20, ge=1, le=100, description="Quantidade máxima de itens."),
    cursor: str | None = Query(
        default=None,
        max_length=64,
        description="Cursor opaco da página anterior (header X-Next-Cursor).",
    ),
    memory: MemoryService = Depends(get_memory_service),
) -> Response:
    """Lista memórias persistidas, filtradas por `topic`, `session_id` e/ou `source`.

    Paginação por CURSOR opaco (não offset inteiro): o `scroll` do Qdrant pagina
    por cursor, não por "pular N". Quando há mais páginas, o próximo cursor vem no
    header `X-Next-Cursor`, a passar de volta em `?cursor=`. Cursor malformado → 422.

    Qdrant fora → 503, nunca uma lista vazia: `MemoryService.list`/`count`
    degradam para `([], None)`, e um `200 []` sem `X-Total-Count` é idêntico a
    "você não tem memórias" — o cliente/UI conclui que o histórico foi perdido
    quando na verdade o banco vetorial só não respondeu. É o mesmo contrato do
    `GET /api/memories/{id}` (404 só quando dá para verificar) e do export.
    """
    if cursor is not None:
        try:
            uuid.UUID(cursor)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="cursor inválido") from exc
    items, next_cursor = await memory.list(
        topic=topic, limit=limit, session_id=session_id, cursor=cursor, source=source
    )
    total = await memory.count(topic=topic, session_id=session_id, source=source)
    if total is None:
        raise HTTPException(
            status_code=503,
            detail="armazenamento de memória indisponível: não é possível listar as memórias",
        )
    # Primeira página VAZIA com `total > 0` só acontece se a listagem falhou:
    # `MemoryService.list` degrada para `([], None)` quando o `scroll` do Qdrant
    # estoura, enquanto o `count` (outra consulta) pode ter respondido — a
    # proteção acima só olha o `count`, ou seja, seria atravessada justamente
    # pelo caso em que o `scroll` caiu e a contagem não. O resultado seria um
    # `200 []` com `X-Total-Count: 7`, exatamente o "parece que o histórico
    # sumiu" que o contrato promete evitar. Com `cursor` informado uma página
    # vazia é legítima (fim da coleção), por isso o check vale só na primeira.
    if cursor is None and not items and total > 0:
        raise HTTPException(
            status_code=503,
            detail="armazenamento de memória indisponível: não é possível listar as memórias",
        )
    headers: dict[str, str] = {}
    if next_cursor:
        headers["X-Next-Cursor"] = next_cursor
    headers["X-Total-Count"] = str(total)
    return JSONResponse(
        content=[item.model_dump(mode="json") for item in items], headers=headers or None
    )


@router.get("/memories/search", response_model=list[MemoryResult])
async def search_memories(
    q: str = Query(..., min_length=1, max_length=2000, description="Consulta textual."),
    limit: int = Query(default=10, ge=1, le=50, description="Máximo de memórias retornadas."),
    min_score: float | None = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Similaridade mínima (0-1). Vazio = default configurado (por provedor).",
    ),
    topic: str | None = Query(default=None, max_length=120, description="Filtra por tópico."),
    session_id: str | None = Query(default=None, max_length=200, description="Filtra por sessão."),
    source: str | None = Query(
        default=None, max_length=200, description="Filtra por fonte (source)."
    ),
    memory: MemoryService = Depends(get_memory_service),
    store: VectorStore = Depends(get_vector_store),
) -> list[MemoryResult]:
    """Busca semântica nas memórias — expõe o `recall` (usado pelo agente) via HTTP.

    Declarada ANTES de `/memories/{memory_id}` para não ser capturada como id.

    Os filtros são os MESMOS de `GET /api/memories` (`topic`, `session_id`,
    `source`): antes o endpoint aceitava só os dois primeiros e um
    `?source=...` era simplesmente ignorado (parâmetro desconhecido não é erro
    no FastAPI), devolvendo memórias de todas as fontes como se o filtro
    tivesse valido.

    Falha de embedding (OpenAI) vira 502 estruturado, espelhando `/api/chat` e os
    endpoints de memória. Sem isto, o `embed` do recall (que roda FORA do try do
    serviço) subia cru e a rota devolvia 500 — violando o "nunca 500".

    Busca sem resultado com o Qdrant fora → 503, nunca `200 []`: o `recall` do
    serviço degrada para lista vazia em qualquer falha do armazenamento (é o
    que o agente precisa, para não derrubar o chat), então uma collection fora
    do ar era indistinguível de "nenhuma memória parecida com isso" — o mesmo
    falso negativo que `GET /api/memories` (503, não lista vazia), `GET
    /api/memories/{id}` (503, não 404) e o export já evitam. Só quando a lista
    vem vazia vale a pena pagar o `ping` para desambiguar; com resultados, não
    há dúvida a resolver.
    """
    threshold = settings.recall_score_threshold if min_score is None else min_score
    try:
        results = await memory.recall(
            q, limit, threshold, topic, session_id=session_id, source=source
        )
    except OpenAIError as exc:
        raise HTTPException(
            status_code=502, detail=f"Falha ao gerar embedding: {exc}"
        ) from exc
    except Exception as exc:
        logger.exception("GET /api/memories/search falhou com erro não-OpenAI")
        raise HTTPException(status_code=502, detail=f"Erro interno: {exc}") from exc
    if not results and not await store.ping():
        raise HTTPException(
            status_code=503,
            detail="armazenamento de memória indisponível: não é possível buscar as memórias",
        )
    return results


# Tamanho de página do export. Não é o `limit` da API (que é bounded por
# request): aqui é o loop interno que varre o store até o último cursor.
_EXPORT_PAGE_SIZE = 100


def _export_markdown(memories: list[StoredMemory]) -> str:
    """Renderiza o backup em Markdown: uma seção por memória, com a metadata."""
    lines = ["# Memórias exportadas", ""]
    for item in memories:
        lines.append(f"## {item.metadata.topic}")
        lines.append("")
        lines.append(f"- data: {item.metadata.date.isoformat()}")
        lines.append(f"- fonte: {item.metadata.source}")
        lines.append(f"- sessão: {item.metadata.session_id}")
        lines.append("")
        lines.append(item.text)
        lines.append("")
    return "\n".join(lines)


@router.get("/memories/export")
async def export_memories(
    topic: str | None = Query(default=None, max_length=120, description="Exporta só um tópico."),
    session_id: str | None = Query(
        default=None, max_length=200, description="Exporta só uma sessão."
    ),
    source: str | None = Query(
        default=None, max_length=200, description="Exporta só uma fonte (source)."
    ),
    format: Literal["json", "markdown"] = Query(
        default="json", description="Formato do arquivo exportado."
    ),
    memory: MemoryService = Depends(get_memory_service),
    store: VectorStore = Depends(get_vector_store),
) -> Response:
    """Exporta TODAS as memórias (backup/portabilidade), paginando por cursor.

    As memórias só existiam dentro do Qdrant: não havia como tirar uma cópia
    antes de apagar um tópico/sessão, nem levar o histórico para outro lugar. O
    export varre o store página a página (o mesmo cursor do `GET /api/memories`,
    sem o teto de 100 por request) e devolve um arquivo pronto para guardar.

    `format=json` (default) inclui a metadata e é reimportável; `format=markdown`
    é o mesmo conteúdo legível, para leitura/diff. Filtros `topic`/`session_id`/
    `source` exportam um recorte (ex.: só um tópico de estudo, ou só o que o
    agente gravou com `source=agent`). Antes o `source` não existia aqui: o
    filtro era ignorado em silêncio (parâmetro desconhecido não é erro no
    FastAPI) e o "backup filtrado" saía com TUDO — um arquivo errado com cara de
    certo.

    Qdrant fora → 503, nunca um arquivo vazio: um "backup" com 0 memória quando
    o banco está indisponível faria o usuário concluir que não tinha nada a
    salvar — e a próxima limpeza apagaria o que existia. Pelo mesmo motivo, uma
    falha NO MEIO da varredura também vira 503 em vez de um arquivo parcial (ver
    o check de página vazia no loop abaixo).
    """
    items: list[StoredMemory] = []
    cursor: str | None = None
    while True:
        page, next_cursor = await memory.list(
            topic=topic,
            limit=_EXPORT_PAGE_SIZE,
            session_id=session_id,
            cursor=cursor,
            source=source,
        )
        if not page and cursor is not None:
            # Página vazia NO MEIO da varredura = a listagem falhou, não o fim
            # da coleção: o `scroll` do Qdrant devolve o último lote JUNTO com
            # `next_page_offset=None` (o fim natural nunca é uma página vazia) e
            # `MemoryService.list` engole a exceção devolvendo `([], None)` —
            # indistinguível de "acabou". Sem este check o export respondia 200
            # com o que já havia coletado: um arquivo PARCIAL com cara de
            # completo, que o usuário levaria como backup antes de apagar o
            # tópico/sessão — e o dano só apareceria na hora de restaurar.
            raise HTTPException(
                status_code=503,
                detail=(
                    "armazenamento de memória ficou indisponível durante o export: "
                    "nenhum arquivo parcial é gerado (tente novamente)"
                ),
            )
        items.extend(page)
        # Cursor repetido = fim da coleção (guarda contra store que devolve o
        # mesmo offset indefinidamente; sem isso o loop nunca terminaria).
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor

    if not items and not await store.ping():
        raise HTTPException(
            status_code=503,
            detail="armazenamento de memória indisponível: não é possível exportar",
        )

    if format == "markdown":
        return Response(
            content=_export_markdown(items),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="memorias.md"'},
        )
    return JSONResponse(
        content=[item.model_dump(mode="json") for item in items],
        headers={"Content-Disposition": 'attachment; filename="memorias.json"'},
    )


@router.get("/topics", response_model=list[str])
async def list_topics(
    limit: int = Query(default=50, ge=1, le=200, description="Quantidade máxima de tópicos."),
    memory: MemoryService = Depends(get_memory_service),
) -> list[str]:
    """Lista os tópicos distintos das memórias existentes (limitado a `limit`)."""
    return await memory.list_topics(limit=limit)


@router.get("/sessions", response_model=list[str])
async def list_sessions(
    limit: int = Query(default=50, ge=1, le=200, description="Quantidade máxima de sessões."),
    memory: MemoryService = Depends(get_memory_service),
) -> list[str]:
    """Lista as sessões de conversa que possuem memórias (limitado a `limit`).

    Complementa `DELETE /api/sessions/{session_id}`: antes não havia como
    descobrir quais sessões existem sem tentar apagar "no escuro".
    """
    return await memory.list_sessions(limit=limit)


@router.get("/topics/counts", response_model=list[TopicCount])
async def list_topic_counts(
    limit: int = Query(default=50, ge=1, le=200, description="Quantidade máxima de tópicos."),
    memory: MemoryService = Depends(get_memory_service),
) -> list[TopicCount]:
    """Lista os tópicos com a contagem de memórias de cada um (para a sidebar)."""
    return await memory.topic_counts(limit=limit)


@router.patch("/topics", response_model=TopicRenamed)
async def rename_topic(
    payload: TopicRename,
    memory: MemoryService = Depends(get_memory_service),
) -> TopicRenamed:
    """Renomeia um tópico (e todas as memórias dele) — o "renomear" da sidebar.

    O nome atual vai no corpo porque tópico é texto livre e pode conter `/`, o
    que exigiria escaping no path. Desfechos: 404 se o tópico de origem não
    existir, 409 se o nome desejado já for de outro tópico (evita fundir dois
    tópicos em silêncio) e 503 se o armazenamento estiver indisponível.
    """
    result = await memory.rename_topic(payload.topic, payload.name)
    if result.status is RenameTopicStatus.UNAVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="armazenamento indisponível: não foi possível renomear o tópico",
        )
    if result.status is RenameTopicStatus.NOT_FOUND:
        raise HTTPException(status_code=404, detail="tópico não encontrado")
    if result.status is RenameTopicStatus.CONFLICT:
        raise HTTPException(
            status_code=409,
            detail=f"já existe um tópico chamado '{payload.name}'",
        )
    return TopicRenamed(topic=payload.name, updated=result.updated)


@router.delete("/topics", status_code=status.HTTP_204_NO_CONTENT)
async def delete_topic(
    topic: str = Query(..., min_length=1, max_length=120, description="Tópico a remover."),
    memory: MemoryService = Depends(get_memory_service),
) -> Response:
    """Remove todas as memórias de um tópico (o "apagar tópico" da sidebar).

    Idempotente: apagar um tópico inexistente também devolve 204. 503 se o
    armazenamento não confirmou a remoção (não mente sucesso).
    """
    if not await memory.delete_topic(topic):
        raise HTTPException(
            status_code=503,
            detail="armazenamento indisponível: não foi possível remover o tópico",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    memory_id: uuid.UUID,
    memory: MemoryService = Depends(get_memory_service),
) -> Response:
    """Remove uma memória pelo id; 503 se o armazenamento não confirmou a remoção.

    O id é tipado como `uuid.UUID` (os ids vêm do Qdrant, sempre UUID): um id
    malformado vira 422 na validação do FastAPI. Como `str` livre, ele chegava
    ao Qdrant, que levantava erro de id inválido — o `MemoryService.delete`
    trata ``Exception`` como "armazenamento indisponível" e o router respondia
    503, dizendo ao cliente que o banco vetorial estava fora quando o problema
    era o id (o GET, para o mesmo id, dizia 404). 422 diz a verdade.
    """
    if not await memory.delete(str(memory_id)):
        raise HTTPException(
            status_code=503,
            detail="armazenamento indisponível: não foi possível remover a memória",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.patch("/memories/{memory_id}", response_model=StoredMemory)
async def update_memory(
    memory_id: uuid.UUID,
    payload: MemoryUpdate,
    memory: MemoryService = Depends(get_memory_service),
) -> StoredMemory:
    """Edita o texto de uma memória, re-embedando no MESMO id.

    Preserva a metadata e o id; só o texto (e o vetor) mudam — editar o texto não
    deve reclassificar nem "mover" a memória. Desfechos: 200 com a memória
    atualizada; 404 se não existir; 503 se o armazenamento estiver indisponível;
    502 se o embedding falhar (nunca 500 cru — regra do AGENTS.md).
    """
    try:
        result = await memory.update(str(memory_id), payload.text)
    except OpenAIError as exc:
        # Espelha create_memory: falha de embedding (OpenAI) vira 502, não 500.
        raise HTTPException(
            status_code=502, detail=f"Falha ao gerar embedding: {exc}"
        ) from exc
    except Exception as exc:
        logger.exception("PATCH /api/memories falhou com erro não-OpenAI")
        raise HTTPException(status_code=502, detail=f"Erro interno: {exc}") from exc
    if result.status is UpdateMemoryStatus.NOT_FOUND:
        raise HTTPException(status_code=404, detail="memória não encontrada")
    if result.status is UpdateMemoryStatus.UNAVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="armazenamento indisponível: não foi possível atualizar a memória",
        )
    if result.memory is None:
        # `UPDATED` sem memória é inconsistência entre service e router: o
        # `assert` que existia aqui virava `AssertionError` cru (500 com
        # traceback, fora dos 502/503 do contrato) e desaparecia com
        # `python -O` — aí o `response_model` estourava com outro 500. 502
        # estruturado mantém a regra do AGENTS.md (nunca 500 cru) e deixa claro
        # que a falha é do servidor, não do request do cliente.
        logger.error("PATCH /api/memories: update devolveu UPDATED sem memória")
        raise HTTPException(
            status_code=502,
            detail="erro interno: a memória não foi devolvida após a atualização",
        )
    return result.memory


@router.get("/memories/{memory_id}", response_model=StoredMemory)
async def get_memory(
    memory_id: uuid.UUID,
    memory: MemoryService = Depends(get_memory_service),
    store: VectorStore = Depends(get_vector_store),
) -> StoredMemory:
    """Retorna uma memória pelo id; 404 se não existir; 503 se o Qdrant estiver
    offline e não der para verificar (não mente "não encontrada" — um 404 falso
    numa indisponibilidade transitória faria o cliente recriar e duplicar)."""
    found = await memory.get(str(memory_id))
    if found is None:
        if not await store.ping():
            raise HTTPException(
                status_code=503,
                detail="armazenamento de memória indisponível: não é possível verificar a memória",
            )
        raise HTTPException(status_code=404, detail="memória não encontrada")
    return found


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    memory: MemoryService = Depends(get_memory_service),
) -> Response:
    """Remove todas as memórias de uma sessão de conversa; 503 se não confirmado."""
    if not await memory.delete_session(session_id):
        raise HTTPException(
            status_code=503,
            detail="armazenamento indisponível: não foi possível remover a sessão",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)