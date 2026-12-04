# Imagem-base pinada por DIGEST (mesmo motivo do backend/Dockerfile): a tag
# `24-alpine` é mutável e pode apontar para outra imagem sem nenhum diff aqui.
# O Dependabot (`docker` em /frontend) mantém o digest atualizado.
#
# Node 24, não 26: é a MESMA versão que o CI (`node-version: "24"` no job
# `frontend`) e o `make frontend-build` usam para `npm ci` + `npm run build`.
# A base estava em `26-alpine`, então a UI servida pelo `docker compose up`
# rodava num runtime que nenhum gate exercitou — build e testes passavam no 24
# e o container subia no 26 sem ninguém validar essa combinação. O bloco
# `ignore` de `node` major no Dependabot (/frontend) trava a base no major do
# CI; patch/minor e o digest continuam automáticos.
FROM node:24-alpine@sha256:da569d43a16b0fb87cfd57abdbf55e8bf7175a19683ebca4328bbddb68061a4c

WORKDIR /app

# `npm ci` (não `npm install`): o package-lock.json está commitado e é o que
# o CI e o `make frontend-build` usam. Com `npm install`, a imagem podia
# resolver versões diferentes das que o CI testou — ou reescrever o lock
# dentro do build — então o container subia com uma árvore de deps que
# nenhum gate viu. O comentário anterior ("sem lockfile no scaffold") ficou
# obsoleto quando o lock foi commitado.
COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# Não rodar o dev server como root: usa o usuário `node` (UID 1000) da
# imagem oficial — se o container fosse comprometido, o dano é limitado ao
# app, não ao host (hardening, mesmo padrão do frontend do eval).
RUN chown -R node:node /app
USER node

EXPOSE 5173

CMD ["npm", "run", "dev"]
