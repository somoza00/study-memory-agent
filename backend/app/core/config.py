"""Settings via pydantic-settings (Qdrant, OpenAI, Langfuse).

Todos os campos têm defaults de dev para manter o app importável sem
variáveis de ambiente obrigatórias (ex.: testes, CI).
"""

from __future__ import annotations

import json
import math
from typing import Annotated, Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Configuração do backend, lida de variáveis de ambiente / `.env`."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    openai_api_key: str | None = None
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "study_memories"
    # API key da REST/gRPC do Qdrant (opcional). Vazio = Qdrant sem auth, que é o
    # default do compose local (portas publicadas só no loopback).
    # Preencha quando o Qdrant NÃO for local-only: sem auth, quem alcança a porta
    # pode ler e APAGAR a collection inteira (DELETE /collections/...). O mesmo
    # valor vai para o server (`QDRANT__SERVICE__API_KEY`, no compose) e para o
    # cliente (`QDRANT_API_KEY`, lido aqui pelo VectorStore) — se só um dos dois
    # lados tiver a chave, o backend sobe e falha em toda operação vetorial.
    qdrant_api_key: str = ""
    agent_model: str = "gpt-4o-mini"
    # Base URL OpenAI-compatível do MODELO DO AGENTE (ex.: OpenCode Zen, Ollama,
    # vLLM, LiteLLM). Vazio = endpoint padrão da OpenAI. Desacopla o projeto de
    # um provedor específico: sem isto, o agente fica preso à OpenAI e o app não
    # roda sem uma chave paga.
    openai_base_url: str | None = None
    # Headers extras do provedor do agente (JSON). Ex.: o OpenCode Go exige um
    # `x-opencode-session` estável para roteamento e cache de prompt.
    openai_extra_headers: Annotated[dict[str, str], NoDecode] = {}
    # --- Embeddings ---
    # "openai" = endpoint OpenAI-compatível (`EMBEDDING_BASE_URL`/`EMBEDDING_API_KEY`);
    # "local"  = ONNX no próprio processo (fastembed), sem chave nem chamada de rede.
    embedding_provider: Literal["openai", "local"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    # Dimensão do vetor da collection: precisa casar com o modelo escolhido
    # (OpenAI text-embedding-3-small = 1536; MiniLM multilíngue local = 384).
    # Trocar de provedor/dimensão exige recriar a collection (ver README).
    embedding_dim: int = 1536
    # Modelo do provedor local (só usado com EMBEDDING_PROVIDER=local).
    local_embedding_model: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    # Diretório dos pesos ONNX baixados; None usa o default do fastembed.
    embedding_cache_dir: str | None = None
    # Embeddings têm provedor PRÓPRIO: o endpoint do agente não serve para eles
    # em geral (ex.: o OpenCode Zen/Go expõe só /chat/completions; mandar
    # embedding para lá devolve 404). Vazio = herda `OPENAI_BASE_URL`
    # (compatibilidade com quem aponta os dois para o mesmo servidor
    # self-hosted); para usar a OpenAI só nos embeddings, defina
    # `EMBEDDING_BASE_URL=https://api.openai.com/v1`.
    embedding_base_url: str | None = None
    # Chave do endpoint de embeddings; vazia = usa a mesma do agente.
    embedding_api_key: str = ""
    # Timeout (segundos) das chamadas ao endpoint de embeddings. O default do
    # SDK da OpenAI é read=600s com 2 retries (até ~30min numa única chamada):
    # um endpoint que aceita a conexão e depois trava prendia
    # POST /api/memories e o recall do chat por meia hora, com /health ainda
    # respondendo "ok". 30s é folgado para gerar um embedding (é uma chamada
    # by-token curta) e devolve o erro rápido o bastante para o 502 estruturado.
    embedding_timeout_seconds: float = 30.0
    # Chave de autenticação da própria API (header X-API-Key) para as rotas /api.
    # None = auth desabilitada (dev). Em produção, defina para fechar a API.
    api_key: str | None = None
    environment: str = "development"
    # --- Recall (busca de memória usada no chat) ---
    # Quantas memórias o chat recupera por mensagem.
    recall_limit: int = 5
    # Similaridade mínima para uma memória contar como relevante. Vazio = default
    # por provedor de embedding (ver `recall_score_threshold`): 0.7 para os
    # embeddings da OpenAI, 0.55 para o modelo local. O 0.7 único era calibrado
    # para a OpenAI; medindo com o MiniLM local, consulta não relacionada fica
    # <= 0.19 de score e memória relevante entre 0.62 e 0.89 — metade dos acertos
    # caía fora do corte e o agente respondia sem contexto.
    recall_min_score: float | None = None
    # Escopo do recall do chat (e da tool `recall_memory`):
    #   "all"     = enxerga memórias de TODAS as sessões (default). É o que o
    #               projeto promete — memória persistente entre sessões — e o
    #               frontend cria uma sessão nova a cada carregamento de página;
    #               com escopo por sessão o agente "esquecia" tudo do dia anterior.
    #   "session" = restringe à sessão atual (isolamento por conversa).
    recall_scope: Literal["all", "session"] = "all"
    # Teto de tempo de UMA resposta do agente (vale para /api/chat e
    # /api/chat/stream). O SDK da OpenAI usa read=600s com 2 retries por
    # default: um provedor que aceita a conexão e trava prendia o request (e a
    # UI, que fica em "carregando") por até ~30min, com o /health respondendo
    # "ok" — o processo está vivo, só a resposta não volta. É o mesmo remédio
    # já aplicado a EMBEDDING_TIMEOUT_SECONDS, que só cobria os embeddings.
    agent_timeout_seconds: float = 120.0
    # Teto do corpo da requisição HTTP em bytes, aplicado no nível ASGI por
    # `core/body_limit.py` ANTES do corpo ser lido/parseado. Os limites de
    # campo do Pydantic (message até 10.000 chars, text até 4.000) só rodam
    # depois que o body inteiro já está na memória; sem este teto um POST
    # gigante (Content-Length enorme ou chunked) consumia RAM do processo sem
    # sequer chegar à validação. 1 MB comporta com folga o schema (mensagem
    # máxima ~40 KB em UTF-8) e corta payloads absurdos com 413. Mesmo remédio
    # do evaluation-framework e do myown-llm-gateway.
    max_request_body_bytes: int = 1_000_000
    # Tracing OTel → Langfuse. Desligado por default: sem o Langfuse no ar, o
    # exporter só gera ruído no log e timeout a cada span. Ligue junto com o
    # profile `observability` do compose.
    langfuse_enabled: bool = False
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = "pk-local"
    langfuse_secret_key: str = "sk-local"

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def _blank_openai_key_means_unset(cls, value: object) -> object:
        """`OPENAI_API_KEY=` vazio no `.env` significa "sem chave", não string vazia.

        O `OpenAIProvider` do Pydantic AI só usa o placeholder `api-key-not-set`
        (para endpoints OpenAI-compatíveis locais que dispensam chave, como
        Ollama/vLLM) quando `api_key is None`. Uma string vazia chega ao
        `AsyncOpenAI`, que levanta `OpenAIError: Missing credentials` já na
        construção do agente — então o chat respondia 503 mesmo com
        `OPENAI_BASE_URL` apontando para um endpoint local sem auth (o `.env`
        copiado do `.env.example` traz `OPENAI_API_KEY=` vazio). Vazio vira
        None e o provider decide: placeholder quando há `OPENAI_BASE_URL`, erro
        claro apontando a variável quando o destino é a OpenAI direta.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_api_key_means_disabled(cls, value: str | None) -> str | None:
        """`API_KEY=` vazio no .env deve significar "auth desabilitada", não
        uma chave literal de string vazia (que bloquearia toda a API)."""
        return value or None

    @property
    def embedding_key(self) -> str:
        """Chave do endpoint de embeddings (cai para a do agente se não houver)."""
        return self.embedding_api_key or self.openai_api_key or ""

    @property
    def embedding_endpoint(self) -> str | None:
        """Base URL efetiva dos embeddings (`EMBEDDING_BASE_URL` ou herda a do agente)."""
        return self.embedding_base_url or self.openai_base_url

    @model_validator(mode="after")
    def _keyless_local_endpoint_needs_explicit_placeholder(self) -> Settings:
        """`OPENAI_BASE_URL` sem chave vira placeholder explícito, não None.

        O `OpenAIProvider` do Pydantic AI só usa `api-key-not-set` quando
        `api_key is None` **e** `OPENAI_API_KEY` não existe no ambiente. O
        compose injeta a variável SEMPRE (`OPENAI_API_KEY: ${OPENAI_API_KEY:-}`)
        e o `.env` copiado do `.env.example` traz `OPENAI_API_KEY=` vazio, então
        o ambiente chega com a chave presente-mas-vazia: `None` passaria direto
        ao `AsyncOpenAI`, que levanta `OpenAIError: Missing credentials` já na
        construção do agente — chat respondia 503 mesmo com `OPENAI_BASE_URL`
        apontando para um Ollama/vLLM local sem autenticação. Com o placeholder
        explícito, o endpoint sem key (que ignora o header) funciona; sem
        `OPENAI_BASE_URL`, a chave continua None e a OpenAI direta segue
        falhando fechado com o erro claro de credencial ausente.
        """
        if self.openai_api_key is None and self.openai_base_url:
            self.openai_api_key = "api-key-not-set"
        return self

    @field_validator("embedding_timeout_seconds")
    @classmethod
    def _positive_embedding_timeout(cls, value: float) -> float:
        """`EMBEDDING_TIMEOUT_SECONDS` precisa ser finito e > 0.

        Zero/negativo falharia toda chamada na hora — e `nan` também passava
        pelo `value <= 0` (qualquer comparação com `nan` é False): o app subia
        com `EMBEDDING_TIMEOUT_SECONDS=nan`, o cliente nascia com
        `httpx.Timeout(nan)` e a primeira chamada de embedding quebrava com um
        erro obscuro. `inf` desligava o teto em silêncio, devolvendo o caso
        "provedor aceita a conexão e trava" que o timeout existe para conter.
        Mesmo `isfinite` que o evaluation-framework já usa nos intervalos dos
        loops de background.
        """
        if not math.isfinite(value) or value <= 0:
            raise ValueError("EMBEDDING_TIMEOUT_SECONDS precisa ser finito e maior que zero")
        return value

    @field_validator("agent_timeout_seconds")
    @classmethod
    def _positive_agent_timeout(cls, value: float) -> float:
        """`AGENT_TIMEOUT_SECONDS` precisa ser finito e > 0.

        `nan` passava pelo `value <= 0` e explodia em runtime:
        `asyncio.wait_for(..., nan)` levanta `ValueError: cannot convert float
        NaN to integer` em TODO chat (500 recorrente depois de um boot que
        parecia saudável). `inf` faz `wait_for` nunca estourar, desligando o
        teto que impede o request de ficar preso num provedor pendurado.
        """
        if not math.isfinite(value) or value <= 0:
            raise ValueError("AGENT_TIMEOUT_SECONDS precisa ser finito e maior que zero")
        return value

    @field_validator("max_request_body_bytes")
    @classmethod
    def _positive_body_limit(cls, value: int) -> int:
        """`MAX_REQUEST_BODY_BYTES=0`/negativo rejeitaria TODA requisição com 413."""
        if value < 1:
            raise ValueError("MAX_REQUEST_BODY_BYTES precisa ser maior que zero")
        return value

    @field_validator("qdrant_port")
    @classmethod
    def _valid_qdrant_port(cls, value: int) -> int:
        """`QDRANT_PORT` precisa ser uma porta TCP válida (1..65535).

        Fora desse intervalo o `AsyncQdrantClient` recebe uma porta inválida:
        a construção do cliente pode nem levantar, mas TODA operação vetorial
        falha em runtime e o backend responde 503 (memórias somem, store vira
        `persisted=False`) sem nenhum erro no boot — o operador só descobre
        olhando `/health/ready`. Falhar no boot, como os demais knobs.
        """
        if not 1 <= value <= 65535:
            raise ValueError("QDRANT_PORT precisa estar entre 1 e 65535")
        return value

    @field_validator("embedding_dim", "recall_limit")
    @classmethod
    def _positive_embedding_and_recall(cls, value: int) -> int:
        """`EMBEDDING_DIM` e `RECALL_LIMIT` precisam ser >= 1.

        `EMBEDDING_DIM=0`/negativo deixa o boot passar, mas `_check_dim` compara
        `len(vector) != 0` em TODO embedding: `POST /api/memories`, o recall do
        chat e a busca falham com 502 depois de a API já ter subido "saudável"
        (e, se a collection ainda não existir, o Qdrant também recusa criar um
        vetor de dimensão zero). `RECALL_LIMIT=0` era clampado em silêncio para
        1 pelo `MemoryService.recall`, então o operador pedia 0 e recebia 1 sem
        aviso — o contrato é "quantas memórias o chat recupera". Falhar no boot
        é melhor do que subir com o recall/embeddings quebrados em runtime.
        """
        if value < 1:
            raise ValueError("EMBEDDING_DIM e RECALL_LIMIT precisam ser maiores ou iguais a 1")
        return value

    @field_validator("recall_min_score", mode="before")
    @classmethod
    def _blank_recall_score_means_unset(cls, value: object) -> object:
        """`RECALL_MIN_SCORE=` vazio no `.env` significa "usa o default do provedor"."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("recall_min_score")
    @classmethod
    def _recall_score_finite_in_unit_range(cls, value: float | None) -> float | None:
        """`RECALL_MIN_SCORE` precisa ser finito e estar em [0, 1].

        O endpoint `/api/memories/search` já prende `min_score` em `ge=0, le=1`,
        mas a variável de ambiente não tinha limite nenhum. `nan`/`inf` passam
        pelo clamp `max(0.0, min(score, 1.0))` do MemoryService de forma
        silenciosa e viram outro limiar: `nan` vira 0.0 (recall traz qualquer
        coisa, enchendo o prompt do agente de memória irrelevante) e `inf` vira
        1.0 (nenhuma memória é recuperada e o agente "esquece" tudo). Fora de
        [0, 1] não existe limiar de similaridade com sentido — falhar no boot,
        como os timeouts, é melhor do que subir com o recall desarmado.
        """
        if value is None:
            return None
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("RECALL_MIN_SCORE precisa ser finito e estar entre 0 e 1")
        return value

    @field_validator("openai_extra_headers", mode="before")
    @classmethod
    def _blank_extra_headers_means_none(cls, value: object) -> object:
        """`OPENAI_EXTRA_HEADERS=` vazio significa "sem header extra" (não erro).

        O compose injeta a variável SEMPRE (`${OPENAI_EXTRA_HEADERS:-}`), então
        com o provedor padrão ela chega como string vazia dentro do container.
        Um dict vazio é o default, mas uma string vazia não é JSON válido: sem
        tratar isto, o pydantic-settings levantava `SettingsError: error parsing
        value for field "openai_extra_headers"` no import do Settings e o
        backend subia em crash-loop no `docker compose up` recém-clonado.

        O campo usa `NoDecode` porque, para tipos complexos, o pydantic-settings
        decodifica o JSON na LEITURA da fonte — antes de qualquer field_validator
        rodar. Com `NoDecode` o valor chega cru aqui e a decisão (vazio => {},
        JSON válido => dict) fica explícita.
        """
        if isinstance(value, str):
            if not value.strip():
                return {}
            try:
                return json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "OPENAI_EXTRA_HEADERS precisa ser um objeto JSON, ex.: "
                    '{"x-opencode-session": "abc"}'
                ) from exc
        return value

    @property
    def recall_score_threshold(self) -> float:
        """Limiar de similaridade efetivo do recall (default depende do provedor)."""
        if self.recall_min_score is not None:
            return self.recall_min_score
        return 0.7 if self.embedding_provider == "openai" else 0.55

    @model_validator(mode="after")
    def _api_key_required_in_production(self) -> Settings:
        """Fail-closed: em produção, subir sem API_KEY é um deploy aberto por
        acidente — melhor o processo nem iniciar do que servir sem auth."""
        if self.environment == "production" and self.api_key is None:
            raise ValueError(
                "environment=production exige API_KEY definida "
                "(auth da API não pode ficar desabilitada em produção)"
            )
        return self


settings = Settings()
