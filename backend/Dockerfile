# Imagem-base pinada por DIGEST do índice multi-arch (não pela tag `3.14-slim`,
# que é mutável): a mesma revisão deste Dockerfile passa a construir sempre a
# mesma base, em vez de mudar sozinha num repush do mantenedor ou numa tag
# trocada no registry. É o padrão que os repos irmãos (myown-llm-gateway,
# evaluation-framework) já seguem, e o Dependabot mantém o digest atualizado —
# o bloco `docker` do .github/dependabot.yml cobre `/backend` e `/frontend`,
# e o job `docker-build` do CI valida o build a cada push/PR.
FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# curl é exigido pelo healthcheck do Docker Compose
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Camada de dependências cacheada (pyproject + pacote presente p/ `pip install .`)
COPY pyproject.toml ./
COPY README.md ./
COPY app ./app
# `local-embeddings` instala o fastembed/onnxruntime: sem ele o provedor de
# embeddings local (EMBEDDING_PROVIDER=local) não sobe no container.
RUN pip install --no-cache-dir ".[local-embeddings]"

COPY . .

# Usuário non-root fixo (UID/GID 10001), mesmo padrão do Dockerfile do
# frontend (`USER node`) e do backend do evaluation-framework (`appuser`).
# Sem isto a API rodava como root: qualquer RCE na aplicação virava root no
# container. O diretório de cache já nasce com dono do appuser, para que um
# volume NOVO herde a permissão certa.
RUN addgroup --system --gid 10001 appuser \
    && adduser --system --uid 10001 --ingroup appuser --no-create-home --disabled-password appuser \
    && mkdir -p /app/.cache/fastembed \
    && chown -R appuser:appuser /app/.cache \
    && chmod -R a+rX /app \
    && chmod 755 /app/docker-entrypoint.sh

# O entrypoint começa como root apenas para acertar o dono do volume de cache
# (um volume criado por uma versão anterior, que rodava como root, fica
# root-owned — e aí o appuser não conseguiria gravar os pesos do embedding) e
# imediatamente reexecuta o CMD como `appuser`, sem deixar processo root.
ENTRYPOINT ["/app/docker-entrypoint.sh"]

EXPOSE 8000

# Healthcheck na PRÓPRIA imagem, não só no `docker-compose.yml`: o compose roda
# este backend com um probe de `/health/ready` (503 quando o Qdrant não
# responde), mas a imagem não tinha sonda nenhuma. `make docker-build` (e o job
# `docker-build` do CI) constroem a MESMA imagem, e quem roda o artefato fora do
# compose — `docker run`, Portainer, Nomad, systemd — ficava sem o que observar:
# `docker ps` mostrava "Up" com o banco vetorial fora. É o mesmo padrão dos
# repositórios irmãos (o Dockerfile do myown-llm-gateway e o do backend do
# evaluation-framework já declaram `HEALTHCHECK`), e completa o hardening já
# feito aqui (usuário non-root, curl presente só para o probe do compose).
#
# Porta INTERNA (fixa no CMD), nunca a do host (${BACKEND_PORT:-8001}); os
# intervalos são os mesmos do healthcheck do serviço `backend` no compose.
# `/health/ready` é readiness de verdade: responde 503 quando o Qdrant está
# fora, então o container não aparece "saudável" sem o armazenamento vetorial.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -fsS http://localhost:8000/health/ready || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
