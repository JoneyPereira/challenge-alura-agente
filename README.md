# Assistente RAG — Split Payment

API que responde perguntas em português com base no **Manual de Integração da
Plataforma Pública de Split Payment — versão 1.0**. Cada resposta fundamentada
inclui a página e o trecho do PDF usados como fonte.

O projeto implementa um RAG de duas etapas: primeiro recupera os trechos mais
relevantes e depois pede ao Gemini que responda apenas com aquele contexto. Embora
o desafio use o termo “agente de IA”, o MVP não usa decisões autônomas ou
ferramentas agentic.

## Documento utilizado

Arquivo:
`data/03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf`.

- 43 páginas;
- aproximadamente 47 mil caracteres extraíveis;
- 39 páginas com texto;
- não exige OCR para o conteúdo usado no MVP;
- aborda integração, fluxos, campos, mensagens, erros, endpoints e headers da
  Plataforma Pública de Split Payment.

O arquivo foi fornecido na pasta `data/` do desafio. A origem e a licença de
redistribuição não estão registradas no próprio repositório; confirme a autorização
antes de publicar uma cópia ou tornar a aplicação permanentemente acessível.

Os demais arquivos existentes em `data/` não são indexados pelo padrão atual.
Outro PDF pode ser selecionado por `DOCUMENT_PATH`, seguido de uma nova ingestão.

## Arquitetura

```text
Ingestão offline

PDF → pypdf → chunks com página e hash → Gemini Embeddings
    → índice FAISS + manifest.json em storage/faiss/

Consulta online

POST /perguntar → autenticação e validação → busca FAISS (top-k)
    → prompt restrito ao contexto → Gemini → resposta estruturada
    → validação dos chunk_ids → resposta + fontes

Documentos enviados

POST /documentos → validação e status processing → worker assíncrono
    → storage/documents/<uuid>/faiss/ → status ready → /perguntar com documento_id
```

A ingestão é separada da API. Assim, o documento não é reenviado e os embeddings
não são recriados em cada inicialização.

## Stack

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.11–3.14 |
| API | FastAPI + Uvicorn |
| RAG | LangChain 1.x |
| LLM | Gemini `gemini-3.5-flash` |
| Embeddings | Gemini `gemini-embedding-2` |
| Vector store | FAISS local |
| Configuração | Pydantic Settings |
| Testes | pytest + HTTPX |
| Qualidade | Ruff |
| Container | Docker, incluindo `linux/arm64` |
| Cloud | OCI Compute |

As versões resolvidas estão fixadas em `uv.lock`, `requirements.txt` e
`requirements-dev.txt`.

## Execução local com uv

Pré-requisitos:

- Python 3.11 ou superior;
- [uv](https://docs.astral.sh/uv/);
- chave válida da Gemini API.

Prepare o ambiente:

```bash
cp .env.example .env
uv sync
```

Edite `.env` e informe pelo menos:

```dotenv
GOOGLE_API_KEY=<sua-chave-gemini>
DEMO_API_KEY=<uma-chave-longa-para-proteger-o-endpoint>
```

Gere o índice:

```bash
uv run python -m src.ingest
```

Se o documento, o modelo de embeddings ou os parâmetros de chunking não mudarem,
uma segunda execução reutilizará o índice. Para recriá-lo explicitamente:

```bash
uv run python -m src.ingest --force
```

Inicie a API:

```bash
uv run uvicorn src.main:app --reload
```

A documentação interativa ficará em `http://localhost:8000/docs`.

### Alternativa com pip

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.ingest
uvicorn src.main:app --reload
```

## API

### Saúde

```bash
curl http://localhost:8000/health
```

O endpoint retorna HTTP 200 somente quando o índice e os clientes Gemini estão
carregados. Caso contrário, retorna HTTP 503 com estado `degraded`.

### Pergunta

```bash
curl -X POST http://localhost:8000/perguntar \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: <DEMO_API_KEY>' \
  -d '{"pergunta":"Quantas transações cada informe pode enviar por requisição?"}'
```

Formato da resposta:

```json
{
  "resposta": "Cada informe pode enviar, no máximo, 1.000 transações por requisição.",
  "fontes": [
    {
      "arquivo": "03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf",
      "pagina": 4,
      "trecho": "Cada informe poderá enviar, no máximo, 1.000 transações por requisição...",
      "chunk_id": "...-p004-c000"
    }
  ]
}
```

Quando o contexto não sustenta a resposta:

```json
{
  "resposta": "Não encontrei essa informação no documento consultado.",
  "fontes": []
}
```

Principais erros:

| HTTP | Situação |
|---:|---|
| 401 | `X-API-Key` ausente ou inválida |
| 422 | pergunta inválida ou acima do limite |
| 429 | limite de requisições excedido |
| 502 | falha ao consultar o provedor de IA |
| 503 | índice, credencial ou autenticação não configurados |
| 504 | timeout do provedor |

### Upload e consulta de um PDF

O upload exige autenticação, extensão `.pdf`, assinatura `%PDF-`, limite de
tamanho (10 MiB por padrão), no máximo 100 páginas e texto extraível. O arquivo
é armazenado como `source.pdf` dentro de um diretório UUID; o nome enviado serve
somente para exibição. O índice original em `storage/faiss` nunca é alterado.

```bash
UPLOAD=$(curl -sS -X POST http://localhost:8000/documentos \
  -H 'X-API-Key: <DEMO_API_KEY>' \
  -F 'arquivo=@./meu-manual.pdf')

DOCUMENTO_ID=$(printf '%s' "$UPLOAD" | python -c \
  'import json,sys; print(json.load(sys.stdin)["documento_id"])')

curl -H 'X-API-Key: <DEMO_API_KEY>' \
  "http://localhost:8000/documentos/$DOCUMENTO_ID"

curl -X POST http://localhost:8000/perguntar \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: <DEMO_API_KEY>' \
  -d '{"documento_id":"'"$DOCUMENTO_ID"'","pergunta":"Qual é o prazo?"}'
```

`POST /documentos` retorna `202` com `status=processing`. O worker extrai e
indexa fora do ciclo HTTP; consulte o status até `ready`. Enquanto o documento
estiver `processing`, perguntas com seu `documento_id` retornam `409`; em caso de
falha retornam `422`. PDFs com o mesmo SHA-256 retornam `409` e não criam uma
segunda cópia.

Os índices são gerados em diretório temporário e trocados atomicamente. O status
e o manifesto permanecem persistidos para que uploads interrompidos sejam
retomados no próximo startup. Falhas não substituem um índice já válido.

### Interface Streamlit

`streamlit_app.py` é um cliente da API: não acessa FAISS, PDFs armazenados ou o
Gemini. Para executar localmente, instale a dependência opcional e configure
somente a URL da API e a chave de demonstração:

```bash
uv sync --extra streamlit
API_BASE_URL=http://localhost:8000 DEMO_API_KEY=<DEMO_API_KEY> \
  uv run streamlit run streamlit_app.py
```

No Streamlit Community Cloud, defina `API_BASE_URL` e `DEMO_API_KEY` nos secrets.
`GOOGLE_API_KEY` deve permanecer exclusivamente na API.

## Configuração

| Variável | Padrão | Descrição |
|---|---|---|
| `DOCUMENT_PATH` | PDF de integração em `data/` | Documento indexado |
| `INDEX_DIR` | `storage/faiss` | Índice e manifesto |
| `DOCUMENTS_DIR` | `storage/documents` | PDFs, status e índices enviados |
| `CHAT_MODEL` | `gemini-3.5-flash` | Modelo de resposta |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Modelo de embeddings |
| `CHUNK_SIZE` | `1000` | Tamanho inicial dos chunks |
| `CHUNK_OVERLAP` | `150` | Sobreposição entre chunks |
| `RETRIEVAL_K` | `4` | Trechos recuperados por pergunta |
| `QUESTION_MAX_LENGTH` | `1000` | Limite efetivo da pergunta |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout da chamada ao Gemini |
| `RATE_LIMIT_REQUESTS` | `30` | Requisições permitidas por janela/IP |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Tamanho da janela do limitador |
| `MAX_UPLOAD_SIZE_BYTES` | `10485760` | Tamanho máximo do PDF recebido |
| `MAX_UPLOAD_PAGES` | `100` | Número máximo de páginas por PDF |
| `MAX_DOCUMENTS` | `100` | Quantidade máxima de documentos armazenados |
| `MAX_STORAGE_BYTES` | `1073741824` | Cota total dos uploads e índices |
| `DOCUMENT_RETENTION_DAYS` | `30` | Política de retenção operacional |
| `TEMPORARY_FILE_RETENTION_SECONDS` | `86400` | Idade para limpeza de uploads temporários |
| `LOG_LEVEL` | `INFO` | Nível de log |

Alterar documento, embeddings ou chunking exige executar a ingestão novamente.

## Testes e qualidade

Execute tudo:

```bash
make check
```

Ou separadamente:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest --cov=src --cov-report=term-missing
```

Os testes usam embeddings e LLM simulados; nenhuma chave ou chamada paga é
necessária. A extração do PDF escolhido também é verificada.

## Avaliação do RAG real

O arquivo `tests/fixtures/evaluation.json` contém 12 casos: perguntas diretas,
paráfrases, comparações entre trechos e perguntas fora do escopo.

Após configurar a chave e executar a ingestão:

```bash
uv run python -m src.evaluate
```

O comando gera:

- `docs/evaluation.md`, com relatório legível;
- `docs/evaluation-results.json`, com resultados estruturados.

Os critérios definidos no planejamento são fonte correta em pelo menos 90% das
perguntas respondíveis, resposta fundamentada em pelo menos 85% e recusa de 100%
das perguntas fora do escopo.

## Docker

O container roda como usuário sem privilégios e possui health check.

```bash
cp .env.example .env
# edite .env

docker compose build
docker compose --profile tools run --rm ingest
docker compose up -d api
docker compose ps
```

O índice original fica no volume `rag-index` e é montado como somente leitura na
API. PDFs e índices de upload ficam no volume persistente `rag-documents`, que
precisa permanecer gravável pelo usuário não-root do container.

Também é possível testar apenas o build:

```bash
docker build --platform linux/arm64 -t assistente-rag-split-payment:local .
```

Em redes corporativas com inspeção TLS, o certificado pode ser fornecido somente
durante o estágio de download, sem ser incluído na imagem final:

```bash
docker build --platform linux/arm64 \
  --secret id=corporate_ca,src=/caminho/ca-corporativa.crt \
  -t assistente-rag-split-payment:local .
```

## Deploy na OCI

O roteiro completo está em [deploy/oci/README.md](deploy/oci/README.md). Ele cobre:

- provisionamento de uma VM Ampere A1;
- regras de rede e firewall;
- configuração de segredos;
- build, ingestão e inicialização com Compose;
- validação externa;
- contingência para falta de capacidade Always Free.

O deploy efetivo requer uma tenancy OCI, credenciais e autorização para criar
recursos. Para exposição prolongada, use HTTPS por proxy reverso; a porta 8000
diretamente é destinada apenas à demonstração controlada.

## Notebook

O notebook [notebooks/prototipo.ipynb](notebooks/prototipo.ipynb) instala o projeto
no Google Colab, solicita a chave de forma interativa e reutiliza os módulos de
ingestão e RAG. Ele não duplica a implementação.

## Estrutura

```text
├── data/                   # documentos fornecidos
├── deploy/oci/             # roteiro de implantação
├── docs/                   # avaliação e evidências
├── notebooks/              # demonstração no Colab
├── src/
│   ├── config.py           # configuração validada
│   ├── document_worker.py   # status, storage e worker de uploads
│   ├── ingest.py           # PDF → chunks → FAISS
│   ├── rag.py              # retrieval e geração fundamentada
│   ├── schemas.py          # contratos Pydantic
│   ├── evaluate.py         # avaliação reproduzível
│   └── main.py             # API FastAPI
├── storage/faiss/          # índice gerado, não versionado
├── storage/documents/      # uploads e índices por UUID, não versionados
├── streamlit_app.py        # cliente Streamlit da API
├── tests/                  # testes e casos de avaliação
├── compose.yaml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Segurança e limitações

- O rate limiting é em memória e adequado apenas a uma instância.
- O índice FAISS e os documentos em JSON são artefatos locais regeneráveis.
- A aplicação aceita PDFs textuais enviados, sem OCR; cada documento possui índice isolado.
- A retenção padrão é de 30 dias conforme a política operacional; a limpeza automática
  implementada cobre arquivos temporários. Programe a remoção dos documentos expirados
  conforme a política do ambiente antes de uma operação prolongada.
- A qualidade depende da extração do PDF, do chunking e do modelo configurado.
- As fontes retornadas são validadas contra os chunks realmente recuperados.
- Chaves ficam somente no ambiente e nunca devem ser incluídas em imagens, logs ou
  screenshots.
- Instâncias OCI Always Free podem estar indisponíveis ou sujeitas às políticas de
  recuperação da Oracle.

## Licença

O código do projeto está sob a licença MIT. Consulte [LICENSE](LICENSE). Essa
licença não concede direitos sobre os documentos existentes em `data/`.
