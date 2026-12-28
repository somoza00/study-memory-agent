"""Configuração de logging (stdlib) com redação de segredos e request-id.

Implementa o que o stub prometia: um handler no logger raiz (se ainda não
existir) e um filtro de redação que troca valores de credencial conhecidos
(OpenAI, auth da própria API, Langfuse) por `***` em qualquer linha de log.
Isso evita vazar segredo via log sem depender de cada call site lembrar de
sanitizar a própria mensagem.

Além da redação, um `X-Request-ID` por request é propagado (ou gerado) e
estampado em toda linha de log do escopo daquele request, mais uma linha de
acesso com método, path, status e duração. Antes, uma linha de log de erro não
dizia a QUE request ela pertencia e não havia latência observável a partir dos
logs — correlacionar um erro com o trace do Langfuse (que usa `event_id`) ou
com o relato de um usuário dependia de adivinhar horário e mensagem.
"""

from __future__ import annotations

import logging
import re
import time
import traceback
import uuid
from contextvars import ContextVar

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import settings

# Id do request em curso. `-` é o default fora de um request (startup, loops de
# background, testes de unidade que logam sem app).
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

REQUEST_ID_HEADER = "x-request-id"
_RESPONSE_REQUEST_ID_HEADER = "X-Request-ID"
# Mesmo teto/alfabeto do gateway: id vem do cliente, então um valor absurdo
# (1 MB de header, quebra de linha, caractere de controle) não pode virar
# mensagem de log nem header de resposta. Fora do padrão = geramos um novo.
_MAX_REQUEST_ID_LENGTH = 128
_REQUEST_ID_RE = re.compile(rf"^[A-Za-z0-9._:@+/-]{{1,{_MAX_REQUEST_ID_LENGTH}}}$")

access_logger = logging.getLogger("app.access")


class SecretRedactionFilter(logging.Filter):
    """Redige valores conhecidos de secret no registro (mensagem e traceback)."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s]

    def _redact(self, text: str) -> str:
        """Troca cada secret conhecido por `***` em `text`."""
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if any(s in msg for s in self._secrets):
            record.msg = self._redact(msg)
            record.args = ()
        # O traceback também carrega o segredo: a mensagem de erro do SDK da
        # OpenAI ecoa a chave ("Incorrect API key provided: sk-..."), e o handler
        # formata o traceback DEPOIS deste filtro — então `logger.exception(...)`
        # vazava a chave mesmo com a mensagem redigida. Formatamos o traceback
        # aqui, redigimos e desligamos `exc_info`, para o `Formatter` reutilizar
        # o `exc_text` já sanitizado (ele só formata o traceback se `exc_text`
        # estiver vazio).
        if record.exc_info:
            record.exc_text = self._redact(
                "".join(traceback.format_exception(*record.exc_info))
            )
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = self._redact(record.exc_text)
        return True


class RequestIdFilter(logging.Filter):
    """Estampa o `request_id` corrente no registro, para o `Formatter` usar."""

    def filter(self, record: logging.LogRecord) -> bool:
        # Só preenche o que não veio explícito no `extra=` do call site.
        if not getattr(record, "request_id", None):
            record.request_id = request_id_var.get()
        return True


def _known_secrets() -> list[str]:
    """Valores de credencial configurados no Settings, prontos para redigir."""
    candidates = [
        settings.openai_api_key,
        # A chave dos EMBEDDINGS é um segredo próprio (`EMBEDDING_API_KEY`), não
        # uma cópia da do agente: o projeto permite apontar os embeddings para
        # outro endpoint (OpenAI só para embedding, OpenCode Zen/Go para o chat).
        # Fora desta lista, um erro do SDK que ecoa a chave ("Incorrect API key
        # provided: sk-...") saía inteiro no log de `/api/memories`, no recall do
        # chat e em qualquer traceback — justamente a chave que não era redigida.
        settings.embedding_api_key,
        # `QDRANT_API_KEY` é credencial de acesso ao banco vetorial (o servidor
        # do compose aceita a mesma chave em `QDRANT__SERVICE__API_KEY`): um
        # erro do qdrant-client que ecoe o header/chave não pode sair inteiro
        # no log — mesmo buraco que a `EMBEDDING_API_KEY` tinha.
        settings.qdrant_api_key,
        settings.api_key,
        settings.langfuse_secret_key,
        settings.langfuse_public_key,
    ]
    # Deduplica preservando a ordem; descarta vazios.
    return list(dict.fromkeys(c for c in candidates if c))


def request_id_from_header(raw: str | None) -> str:
    """Devolve o id do cliente quando ele é utilizável; senão gera um novo.

    O cliente pode já ter um id (proxy, load balancer, SDK) e reusá-lo é o que
    torna possível seguir um request por vários serviços; um valor fora do
    alfabeto esperado é descartado em vez de ecoado, porque ele vai para o log e
    para o header de resposta.
    """
    if raw and _REQUEST_ID_RE.match(raw):
        return raw
    return str(uuid.uuid4())


class RequestContextMiddleware:
    """Propaga/gera `X-Request-ID` e loga uma linha de acesso por request.

    ASGI puro (não `BaseHTTPMiddleware`): este backend tem `POST /api/chat/stream`
    (SSE). O `BaseHTTPMiddleware` embrulha o `receive`/`send` e atrapalha
    streaming e detecção de desconexão do cliente; aqui só observamos as
    mensagens que passam.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            # lifespan/websocket: não há request HTTP para logar aqui.
            await self.app(scope, receive, send)
            return

        incoming = Headers(scope=scope).get(REQUEST_ID_HEADER)
        request_id = request_id_from_header(incoming)
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = MutableHeaders(scope=message)
                if _RESPONSE_REQUEST_ID_HEADER not in headers:
                    headers[_RESPONSE_REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000
            access_logger.log(
                logging.INFO if status_code < 500 else logging.ERROR,
                "request %s %s -> %s em %.1fms",
                scope.get("method", "-"),
                scope.get("path", "-"),
                status_code,
                duration_ms,
            )
            request_id_var.reset(token)


def configure_logging(level: int = logging.INFO) -> None:
    """Garante um handler no logger raiz e aplica redação de segredos.

    Idempotente: não duplica handler nem reaplica os filtros se já presentes.
    Deve ser chamado uma vez no lifespan da aplicação. O `request_id` entra no
    formato das linhas para correlacionar todos os logs de um mesmo request.
    """
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        stream = logging.StreamHandler()
        stream.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s")
        )
        root.addHandler(stream)
    for existing in root.handlers:
        if not any(isinstance(f, SecretRedactionFilter) for f in existing.filters):
            existing.addFilter(SecretRedactionFilter(_known_secrets()))
        if not any(isinstance(f, RequestIdFilter) for f in existing.filters):
            existing.addFilter(RequestIdFilter())
