# Assistente RAG — Split Payment

API que responde perguntas em português com base no **Manual de Integração da
Plataforma Pública de Split Payment — versão 1.0**. Cada resposta fundamentada
inclui a página e o trecho do PDF usados como fonte.

O projeto implementa um RAG de duas etapas: primeiro recupera os trechos mais
relevantes e depois pede ao Gemini que responda apenas com aquele contexto. Embora
o desafio use o termo “agente de IA”, o MVP não usa decisões autônomas ou
ferramentas agentic.

> Escopo: este repositório entrega as Fases 1 a 8 de [PLANEJAMENTO.md](PLANEJAMENTO.md).
> A interface Streamlit (Fase 9) e o upload de PDFs (Fase 10) permanecem planejados
> e **não** estão implementados.

## Documento utilizado

Arquivo:
`data/03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf`.

- 43 páginas;
- aproximadamente 47 mil caracteres extraíveis;
- 39 páginas com texto;
- não exige OCR para o conteúdo usado no MVP;
- aborda integração, fluxos, campos, mensagens, erros, endpoints e headers da
  Plataforma Pública de Split Payment.

A extração é verificada automaticamente em `tests/test_documents.py`: número de
páginas, numeração preservada e presença de um trecho conhecido na página 4.

O arquivo foi fornecido na pasta `data/` do desafio. A origem e a licença de
redistribuição não estão registradas no próprio repositório; confirme a autorização
antes de publicar uma cópia ou tornar a aplicação permanentemente acessível.

Outro PDF textual pode ser selecionado por `DOCUMENT_PATH`, seguido de uma nova
ingestão.

## Arquitetura

```text
Ingestão offline

PDF → pypdf → chunks com página e chunk_id → Gemini Embeddings
    → index.faiss + chunks.jsonl + manifest.json em storage/faiss/

Consulta online

POST /perguntar → rate limit → autenticação → validação
    → embedding da pergunta → busca FAISS (top-k)
    → prompt restrito ao contexto → Gemini → JSON estruturado
    → validação dos chunk_ids citados → resposta + fontes
```

A ingestão é separada da API: o documento não é reprocessado e os embeddings não
são recriados a cada inicialização. A API monta o índice em modo somente leitura.

Duas decisões merecem destaque:

- **Persistência sem pickle.** O índice é gravado como FAISS binário + JSON Lines
  + manifesto, e não com o `save_local` do LangChain, que exige
  `allow_dangerous_deserialization=True` na recarga. O processo que lê o índice não
  é o mesmo que o gerou, e desserializar objetos arbitrários em produção é risco
  desnecessário.
- **Citação verificada.** O modelo devolve os `chunk_id` que usou; a aplicação
  descarta identificadores que não estejam entre os trechos realmente recuperados.
  Uma afirmação sobre o documento que sobre sem nenhuma fonte válida é convertida
  em recusa, em vez de ser entregue sem citação.

## Stack

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.12+ (validado em 3.14; imagem em 3.12) |
| API | FastAPI + Uvicorn |
| Chunking | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| LLM | Gemini `gemini-3.5-flash-lite` via `langchain-google-genai` |
| Embeddings | Gemini `gemini-embedding-2` |
| Leitura do PDF | `pypdf` |
| Vector store | `faiss-cpu` (IndexFlatIP com vetores normalizados) |
| Configuração | Pydantic Settings |
| Testes | pytest + TestClient do FastAPI |
| Qualidade | Ruff |
| Container | Docker, incluindo `linux/arm64` |
| Cloud | OCI Compute |

Versões fixadas em `requirements.txt` e `requirements-dev.txt`. O pacote
`langchain-community` foi deixado de fora de propósito: está em processo de
descontinuação, e as únicas peças que viriam dele (loader de PDF e wrapper FAISS)
são pequenas e ficam mais previsíveis implementadas no projeto.

> **Modelos.** Os identificadores ficam em variáveis de ambiente e foram
> confirmados nesta chave em 2026-08-01. Confirme antes de indexar e antes de cada
> deploy: `python -m src.check_models` lista os modelos visíveis para a sua chave e
> aponta se `CHAT_MODEL` e `EMBEDDING_MODEL` existem. O planejamento previa
> `gemini-3.5-flash`; o projeto usa o `flash-lite` pelos motivos registrados em
> [Avaliação do RAG real](#avaliação-do-rag-real).

## Execução local

Pré-requisitos: Python 3.12 ou superior e uma chave válida da Gemini API. O piso é
3.12 porque `numpy==2.5.1` não publica wheel para cp311.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows Git Bash / WSL: source .venv/Scripts/activate
python -m pip install -r requirements.txt

cp .env.example .env
```

Edite `.env` e informe pelo menos:

```dotenv
GOOGLE_API_KEY=<sua-chave-gemini>
DEMO_API_KEY=<uma-chave-longa-para-proteger-o-endpoint>
```

### Como Gerar uma Chave Longa

Você pode gerar uma string segura de 64 caracteres (256 bits) direto no terminal:

```txt
Linux/Mac (OpenSSL): openssl rand -hex 32
Python: python -c "import secrets; print(secrets.token_hex(32))"
Node.js: node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
```

Confirme os modelos, gere o índice e suba a API:

```bash
python -m src.check_models
python -m src.ingest
python -m uvicorn src.main:app --reload
```

A documentação interativa fica em `http://localhost:8000/docs`.

Se o documento, o modelo de embeddings ou os parâmetros de chunking não mudarem,
uma segunda execução de `src.ingest` reutiliza o índice. Para recriá-lo:

```bash
python -m src.ingest --force
```

O índice é gerado em diretório temporário e só substitui o anterior após concluir
com sucesso: uma falha de cota no meio da ingestão não deixa a API sem índice.

## API

### `GET /health`

```bash
curl http://localhost:8000/health
```

Retorna HTTP 200 apenas quando o índice e os clientes do Gemini estão carregados.
Caso contrário, HTTP 503 com `status: degraded` e a lista do que falta. O endpoint
não chama o LLM.

```json
{
  "status": "ok",
  "indice_carregado": true,
  "documento": "03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf",
  "trechos_indexados": 74,
  "detalhes": []
}
```

### `POST /perguntar`

```bash
curl -X POST http://localhost:8000/perguntar \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: <DEMO_API_KEY>' \
  -d '{"pergunta":"Qual media type a API usa para notificar erros e em qual RFC ele se baseia?"}'
```

Resposta real da execução de 2026-08-01:

```json
{
  "resposta": "A API utiliza o media type application/problem+json, baseando-se em um objeto descrito na especificação técnica RFC 7807.",
  "fontes": [
    {
      "arquivo": "03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf",
      "pagina": 35,
      "trecho": "Para notificar erros nas requisições ou problemas internos, a API utiliza um objeto baseado no padrão descrito na especificação técnica RFC 7807...",
      "chunk_id": "03153733-manual-de-integracao-plataforma-p035-c003"
    }
  ]
}
```

Quando o contexto recuperado não sustenta a resposta:

```json
{
  "resposta": "Não encontrei essa informação no documento consultado.",
  "fontes": []
}
```

Erros — nenhum deles expõe segredos ou stack trace:

| HTTP | Situação |
|---:|---|
| 401 | `X-API-Key` ausente ou inválida |
| 422 | pergunta vazia, curta demais ou acima de `QUESTION_MAX_LENGTH` |
| 429 | limite de requisições excedido (com `Retry-After`) |
| 502 | falha ao consultar o provedor de IA |
| 503 | índice, credencial ou autenticação não configurados |
| 504 | timeout do provedor |

Toda resposta traz `X-Request-ID`, também presente nos logs junto de método, rota,
status e latência. O corpo da pergunta não é registrado.

## Configuração

| Variável | Padrão | Descrição |
|---|---|---|
| `GOOGLE_API_KEY` | — | Chave da Gemini API (obrigatória) |
| `DEMO_API_KEY` | — | Chave exigida em `X-API-Key` (obrigatória) |
| `DOCUMENT_PATH` | PDF em `data/` | Documento indexado |
| `INDEX_DIR` | `storage/faiss` | Índice, trechos e manifesto |
| `CHAT_MODEL` | `gemini-3.5-flash-lite` | Modelo de resposta |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Modelo de embeddings |
| `EMBEDDING_DIMENSIONS` | — | Trunca o embedding, quando o modelo suporta |
| `CHUNK_SIZE` | `1000` | Tamanho dos chunks |
| `CHUNK_OVERLAP` | `150` | Sobreposição entre chunks |
| `RETRIEVAL_K` | `10` | Trechos recuperados por pergunta |
| `QUESTION_MAX_LENGTH` | `1000` | Limite efetivo da pergunta |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout da chamada ao Gemini |
| `PROVIDER_MAX_ATTEMPTS` | `3` | Tentativas em falha transitória do provedor |
| `RATE_LIMIT_REQUESTS` | `30` | Requisições permitidas por janela/IP |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Tamanho da janela do limitador |
| `LOG_LEVEL` | `INFO` | Nível de log |

Alterar documento, modelo de embeddings ou chunking exige nova ingestão; o
manifesto registra a combinação usada e a próxima execução detecta a diferença.

## Testes e qualidade

```bash
python -m pip install -r requirements-dev.txt
make check          # ou os comandos abaixo
```

```bash
python -m ruff check src tests
python -m ruff format --check src tests
python -m pytest --cov=src --cov-report=term-missing
```

87 testes, cobrindo extração do PDF real, ingestão idempotente e troca atômica do
índice, composição RAG, validação de citações, política de retry do provedor e o
contrato HTTP completo. Os provedores são simulados: nenhum teste consome chave ou
chamada paga.

## Avaliação do RAG real

Os testes automatizados verificam contratos, não a qualidade das respostas. Essa
parte é medida por um conjunto de 12 casos em `tests/fixtures/evaluation.json`:
5 perguntas diretas, 3 paráfrases, 2 que dependem de mais de um trecho e 2
deliberadamente fora do escopo.

Com a chave configurada e o índice gerado:

```bash
python -m src.evaluate
```

O comando produz `docs/evaluation.md` (relatório legível) e
`docs/evaluation-results.json` (resultados estruturados), e sai com código 1 se
algum critério ficar abaixo do mínimo:

| Critério | Mínimo |
|---|---:|
| Fonte correta nas perguntas respondíveis | 90% |
| Resposta correta nas perguntas respondíveis | 85% |
| Citação em respostas que afirmam informação do documento | 100% |
| Recusa correta nas perguntas fora do escopo | 100% |

### Estado atual: executada em 2026-08-01, ainda sem corrida completa

A avaliação foi executada contra a API real e revelou três defeitos, todos
corrigidos. O relatório mais recente está em [docs/evaluation.md](docs/evaluation.md).

O que a execução encontrou:

- **Resposta do modelo era descartada.** `gemini-3.5-flash` devolve o conteúdo em
  blocos e inclui o raciocínio entre eles. A extração concatenava tudo e o JSON da
  resposta era montado junto com texto de raciocínio contendo chaves, o que fazia
  o parser guloso casar um intervalo inválido e recusar a saída. Blocos de
  raciocínio agora são ignorados e o JSON é localizado com o decodificador, não
  com `{.*}`.
- **A avaliação não terminava.** Sem backoff, o primeiro 429 derrubava todos os
  casos seguintes. Há retry exponencial que respeita o `retryDelay` do servidor,
  e uma pausa entre casos (`--pausa`, padrão 6 s).
- **`k=4` era baixo demais.** Medindo o ranking de cada página esperada, apenas
  7 dos 10 casos respondíveis tinham *todas* as páginas necessárias entre os
  trechos recuperados. Com `k=10` são 9 de 10.

Ajuste registrado: `RETRIEVAL_K` passou de **4 para 10**; `CHUNK_SIZE` e
`CHUNK_OVERLAP` continuam em 1000 / 150 — uma varredura por 1000/150, 800/160 não
alterou o recall.

**O caso `d01` continua falhando e é uma limitação conhecida.** A pergunta pede um
número ("no máximo 1.000 transações por requisição") cujo trecho existe no índice,
na página 4, mas fica em 13º lugar: o chunk mistura a frase com descrições de
fluxo, e a similaridade densa dilui o termo literal. Subir `k` para 14 resolveria
esse caso, mas seria ajustar o parâmetro ao ranking de um caso do próprio conjunto
de avaliação, colocando 19% do documento em cada prompt. A correção adequada é
busca híbrida (densa + termos), fora do escopo deste MVP.

**Falta uma corrida completa dos 12 casos.** A última execução (`flash-lite`,
`k=10`) completou 8 casos, dos quais 7 passaram; os 4 restantes pararam por cota
diária de embeddings. Reexecute com:

```bash
python -m src.evaluate
```

### Cotas do free tier que afetam a avaliação

Medidas nesta chave, em 2026-08-01:

| Recurso | Limite free tier |
|---|---|
| `gemini-embedding-2` | 100/minuto e **1000/dia** (cada texto do lote conta) |
| `gemini-3.5-flash` | **20/dia** — insuficiente para os 12 casos com folga |
| `gemini-3.5-flash-lite` | bem maior; é o padrão do projeto por isso |

`CHAT_MODEL` passou a `gemini-3.5-flash-lite`: além da cota, ele respondeu em
~1,5 s contra ~3,7 s do `flash`, com a mesma qualidade nos casos executados.
Trocar `CHAT_MODEL` não exige reindexação; trocar `EMBEDDING_MODEL` exige.
O `flash-lite` ignora `temperature`, então a saída não é estritamente determinística.

Uma ingestão completa consome 74 requisições de embedding e a avaliação consome 12
— o limite diário só aperta quando se varre parâmetros, que reindexa a cada
configuração testada.

## Docker

O container roda como usuário sem privilégios, com sistema de arquivos somente
leitura e health check.

```bash
cp .env.example .env      # e edite

docker compose build
docker compose --profile tools run --rm ingest
docker compose up -d api
docker compose ps
```

O índice fica no volume `rag-index`, gravado pela tarefa `ingest` e montado como
somente leitura na API. O volume é montado em `/app/storage`, e não diretamente em
`/app/storage/faiss`: a troca atômica do índice usa `rename`, que não funciona
quando o próprio diretório do índice é o ponto de montagem.

Para validar a arquitetura de destino antes do deploy:

```bash
docker build --platform linux/arm64 -t assistente-rag-split-payment:local .
```

`faiss-cpu` publica wheel `abi3` (`cp310-abi3`) para `manylinux_2_28_aarch64`, e
`numpy==2.5.1` publica `cp312`/`cp313`/`cp314` para a mesma plataforma — daí a
imagem `python:3.12-slim`.

Em redes corporativas com inspeção TLS, o certificado é fornecido apenas ao
estágio de download e não entra na imagem final:

```bash
docker build --platform linux/arm64 \
  --secret id=corporate_ca,src=/caminho/ca-corporativa.crt \
  -t assistente-rag-split-payment:local .
```

**Estado atual: imagem construída e validada em 2026-08-01** (Docker 29.5.3).

- `linux/amd64`: build concluído, imagem de 542 MB em disco.
- `linux/arm64`: build concluído, 111 MB comprimidos — a arquitetura da Ampere A1.
- Container em execução com sistema de arquivos somente leitura, usuário sem
  privilégios e o índice montado read-only: `HEALTHCHECK` reportou `healthy` e
  `GET /health` devolveu `status: ok` com os 74 trechos carregados.
- Contrato HTTP conferido no container: `POST /perguntar` sem `X-API-Key` devolve
  401, e com a chave devolve 200.

O primeiro build falhou com `No matching distribution found for numpy==2.5.1`: a
imagem estava fixada em `python:3.11-slim` e `numpy` 2.5.1 exige `>=3.12`. A base,
o `requires-python` do `pyproject.toml` e o alvo do Ruff foram alinhados em 3.12.

## Deploy na OCI

O roteiro está em [deploy/oci/README.md](deploy/oci/README.md) e cobre validação
do build ARM64, provisionamento da VM Ampere A1, rede e firewall, segredos, build
e ingestão com Compose, validação externa e contingência para falta de capacidade
Always Free.

**Estado atual: não implantado.** O deploy exige uma tenancy OCI, credenciais e
autorização para criar recursos, que não estão disponíveis neste repositório.
Para exposição prolongada, use HTTPS por proxy reverso; a porta 8000 exposta
diretamente serve apenas a uma demonstração controlada e temporária.

## Notebook

[notebooks/prototipo.ipynb](notebooks/prototipo.ipynb) clona o projeto no Google
Colab, instala as dependências fixadas, pede a chave com `getpass` e **reutiliza os
módulos de `src/`** — ingestão, `RagService` e o runner de avaliação são os mesmos
usados pela API. Demonstra uma pergunta respondível e uma fora do escopo.

## Estrutura

```text
├── data/                   # documento de referência
├── deploy/oci/             # roteiro de implantação
├── docs/                   # relatório de avaliação
├── notebooks/              # demonstração no Colab
├── src/
│   ├── config.py           # configuração validada
│   ├── documents.py        # leitura do PDF e chunking
│   ├── vectorstore.py      # índice FAISS, manifesto e troca atômica
│   ├── providers.py        # clientes Gemini atrás de protocolos
│   ├── ingest.py           # PDF → chunks → FAISS
│   ├── rag.py              # recuperação e geração fundamentada
│   ├── schemas.py          # contratos Pydantic
│   ├── evaluate.py         # avaliação reproduzível
│   ├── check_models.py     # conferência dos modelos configurados
│   └── main.py             # API FastAPI
├── storage/faiss/          # índice gerado, não versionado
├── tests/                  # testes e casos de avaliação
├── compose.yaml
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Segurança e limitações

- Segredos ficam apenas em variáveis de ambiente. `.env` está em `.gitignore` e
  `.dockerignore`; nada de chave entra na imagem ou nos logs.
- O rate limiting é em memória e vale para uma única instância; múltiplas réplicas
  exigiriam um contador compartilhado.
- O contexto recuperado é tratado como dado, não como instrução: o prompt manda
  ignorar ordens embutidas no documento.
- As fontes retornadas são validadas contra os trechos realmente recuperados.
- Um timeout de leitura protege a requisição, mas a chamada ao provedor pode
  continuar em segundo plano até o próprio timeout do cliente.
- A qualidade depende da extração do PDF, do chunking e do modelo configurado. A
  Fase 5 já rodou contra a API real, mas ainda falta uma corrida completa dos 12
  casos antes de considerar o MVP validado.
- A busca é puramente densa. Perguntas por um valor literal enterrado num trecho
  de assunto misto podem não recuperar a página certa mesmo com `k=10` — é o caso
  `d01` da avaliação. Busca híbrida resolveria; não está no escopo do MVP.
- O free tier do Gemini limita embeddings a 1000/dia e a geração por dia varia
  muito entre modelos. Uma demonstração pública pode esgotar a cota e passar a
  devolver 502.
- Sem TLS na porta 8000: use proxy reverso para qualquer exposição além de uma
  demonstração curta.
- Instâncias OCI Always Free podem estar indisponíveis ou sujeitas às políticas de
  recuperação da Oracle.

## O que falta para fechar o MVP

1. **Fase 5 — uma corrida completa dos 12 casos.** A avaliação foi executada, os
   defeitos que ela expôs foram corrigidos e `RETRIEVAL_K` foi ajustado, mas a
   última corrida parou em 8 casos por cota diária de embeddings. Basta repetir
   `python -m src.evaluate` num dia com cota disponível. O caso `d01` deve
   continuar falhando: é a limitação de busca densa descrita acima.
2. **Fase 8 — deploy na OCI.** Exige tenancy, credenciais e autorização para criar
   recursos, que não existem neste ambiente (não há OCI CLI nem `~/.oci/config`).
   O roteiro está pronto e a imagem `linux/arm64` já foi construída e validada
   localmente.

A **Fase 7** está concluída: imagem construída nas duas arquiteturas e container
validado em execução.

## Licença

O código do projeto está sob a licença MIT. Consulte [LICENSE](LICENSE). Essa
licença não concede direitos sobre os documentos existentes em `data/`.
