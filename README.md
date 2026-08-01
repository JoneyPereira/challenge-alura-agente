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
| Linguagem | Python 3.11+ (validado em 3.14) |
| API | FastAPI + Uvicorn |
| Chunking | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| LLM | Gemini `gemini-3.5-flash` via `langchain-google-genai` |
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

> **Modelos.** Os identificadores acima vêm do planejamento e ficam em variáveis de
> ambiente. Confirme a disponibilidade antes de indexar e antes de cada deploy:
> `python -m src.check_models` lista os modelos visíveis para a sua chave e aponta
> se `CHAT_MODEL` e `EMBEDDING_MODEL` existem.

## Execução local

Pré-requisitos: Python 3.11 ou superior e uma chave válida da Gemini API.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

cp .env.example .env
```

Edite `.env` e informe pelo menos:

```dotenv
GOOGLE_API_KEY=<sua-chave-gemini>
DEMO_API_KEY=<uma-chave-longa-para-proteger-o-endpoint>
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
  -d '{"pergunta":"Quantas transações cada informe pode enviar por requisição?"}'
```

```json
{
  "resposta": "Cada informe pode enviar, no máximo, 1.000 transações por requisição.",
  "fontes": [
    {
      "arquivo": "03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf",
      "pagina": 4,
      "trecho": "OBS.: Cada informe poderá enviar, no máximo, 1.000 transações por requisição...",
      "chunk_id": "03153733-manual-de-integracao-plataforma-p004-c000"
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
| `CHAT_MODEL` | `gemini-3.5-flash` | Modelo de resposta |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Modelo de embeddings |
| `EMBEDDING_DIMENSIONS` | — | Trunca o embedding, quando o modelo suporta |
| `CHUNK_SIZE` | `1000` | Tamanho dos chunks |
| `CHUNK_OVERLAP` | `150` | Sobreposição entre chunks |
| `RETRIEVAL_K` | `4` | Trechos recuperados por pergunta |
| `QUESTION_MAX_LENGTH` | `1000` | Limite efetivo da pergunta |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout da chamada ao Gemini |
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

74 testes, cobrindo extração do PDF real, ingestão idempotente e troca atômica do
índice, composição RAG, validação de citações e o contrato HTTP completo. Os
provedores são simulados: nenhum teste consome chave ou chamada paga.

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

**Estado atual: a avaliação ainda não foi executada** — ela exige uma chave real
da Gemini API. `docs/evaluation.md` traz as instruções e será sobrescrito na
primeira execução. Os valores de `CHUNK_SIZE`, `CHUNK_OVERLAP` e `RETRIEVAL_K`
continuam nos pontos de partida do planejamento (1000 / 150 / 4); qualquer ajuste
deve ser registrado aqui junto com o resultado que o motivou.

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

`faiss-cpu` publica wheel `abi3` para `manylinux_2_28_aarch64`, compatível com a
imagem `python:3.11-slim` usada aqui.

Em redes corporativas com inspeção TLS, o certificado é fornecido apenas ao
estágio de download e não entra na imagem final:

```bash
docker build --platform linux/arm64 \
  --secret id=corporate_ca,src=/caminho/ca-corporativa.crt \
  -t assistente-rag-split-payment:local .
```

**Estado atual: a imagem não foi construída neste repositório** — não há daemon
Docker disponível no ambiente de desenvolvimento usado. O `Dockerfile` e o
`compose.yaml` estão prontos, mas o build precisa ser executado antes do deploy.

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
- A qualidade depende da extração do PDF, do chunking e do modelo configurado —
  por isso a Fase 5 é um passo obrigatório antes de considerar o MVP validado.
- Sem TLS na porta 8000: use proxy reverso para qualquer exposição além de uma
  demonstração curta.
- Instâncias OCI Always Free podem estar indisponíveis ou sujeitas às políticas de
  recuperação da Oracle.

## O que falta para fechar o MVP

Três itens do planejamento dependem de credenciais ou infraestrutura que não estão
neste ambiente:

1. **Fase 5** — executar `python -m src.evaluate` com uma chave real e registrar o
   resultado (e eventuais ajustes de chunking/`k`).
2. **Fase 7** — construir a imagem, validar `linux/arm64` e implantar na OCI.
3. **Fase 8** — anexar a URL pública ou a evidência do deploy.

Tudo o mais está implementado, testado e documentado.

## Licença

O código do projeto está sob a licença MIT. Consulte [LICENSE](LICENSE). Essa
licença não concede direitos sobre os documentos existentes em `data/`.
