# Planejamento — Assistente RAG para Consulta de Documento Interno

> Revisado em 02/08/2026. Este documento consolida o planejamento original
> (31/07/2026) e a revisão de deploy que substituiu a OCI pelo Streamlit
> Community Cloud. O projeto é chamado de “agente de IA” no contexto do desafio,
> mas o MVP usa uma arquitetura RAG de duas etapas (*retrieve then generate*),
> mais simples, previsível e adequada à consulta de um documento.

## Histórico de revisões

| Data | Mudança |
|---|---|
| 31/07/2026 | Planejamento original: API FastAPI, Docker e deploy em VM na OCI. Streamlit previsto como Fase 9 pós-MVP, na forma de cliente HTTP da API. |
| 02/08/2026 | **Pivô de deploy.** A implantação na OCI travou por rede/configuração da VM. O Streamlit Community Cloud passou a ser a plataforma de exposição pública, eliminando VM, Docker e firewall do caminho crítico. A interface deixou de ser cliente da API e passou a consumir o mesmo núcleo em processo. Os dois planejamentos foram consolidados neste arquivo. |

## 1. Contexto e objetivo

Colaboradores frequentemente precisam abrir e vasculhar documentos internos para
encontrar informações simples. O objetivo deste projeto é disponibilizar um
agente capaz de responder perguntas em português com base exclusiva em um
documento de referência, indicando as páginas e os trechos usados na resposta.

A solução utiliza **RAG (Retrieval-Augmented Generation)**: o documento é
processado e indexado previamente; a cada pergunta, os trechos mais relevantes
são recuperados e enviados a um LLM para produzir uma resposta fundamentada.

### Resultado esperado

- documento de referência versionado em `data/` ou com instruções reproduzíveis
  para obtê-lo;
- processo de ingestão que gere e persista um índice vetorial;
- agente que responda perguntas retornando as fontes consultadas;
- testes automatizados e um conjunto de avaliação com respostas esperadas;
- **aplicação acessível publicamente**, sem exigir que o usuário abra o arquivo;
- documentação suficiente para reproduzir a execução local e o deploy.

## 2. Escopo do MVP

### Incluído

- Um **PDF textual**, com texto selecionável e sem necessidade de OCR.
- Perguntas e respostas em português.
- Indexação offline e consulta online.
- RAG de duas etapas, sem memória conversacional.
- Respostas restritas ao documento, acompanhadas de página e trecho-fonte.
- **Interface de chat em Streamlit**, publicada no Streamlit Community Cloud.
- API FastAPI com autenticação simples, para consumo programático.

### Fora do escopo

- PDFs digitalizados, OCR e extração avançada de tabelas.
- Upload dinâmico ou suporte simultâneo a múltiplos documentos (ver §11).
- Conversas com memória persistente entre sessões.
- Banco vetorial gerenciado, alta disponibilidade e escalabilidade horizontal.
- Uso autônomo de ferramentas pelo LLM (*agentic RAG*).

Esses itens são melhorias futuras e não devem bloquear a entrega do MVP.

## 3. Decisões técnicas

| Camada | Planejado em 31/07 | Adotado |
|---|---|---|
| Linguagem | Python 3.11 | **Python 3.12+** — `numpy==2.5.1` não publica wheel cp311 |
| Documento | Um PDF textual | Manual de Integração da Plataforma Pública de Split Payment v1.0 |
| Orquestração | LangChain | Apenas `langchain-core` e `langchain-text-splitters`; **sem `langchain-community`** |
| Loader | `PyPDFLoader` | `pypdf` direto — o loader e o wrapper FAISS do LangChain são pequenos e ficam mais previsíveis implementados no projeto |
| Text splitter | `RecursiveCharacterTextSplitter` | igual |
| LLM | `gemini-3.5-flash` | **`gemini-3.5-flash-lite`** — cota do `flash` é de 20/dia, insuficiente; o lite responde em ~1,5 s contra ~3,7 s, com a mesma qualidade nos casos medidos |
| Embeddings | `gemini-embedding-2` | igual |
| Integração Gemini | `langchain-google-genai` 4+ | igual |
| Vector store | FAISS local persistido | FAISS `IndexFlatIP` + JSON Lines + manifesto, **sem pickle** |
| Interface | — | Streamlit |
| API | FastAPI + Uvicorn | igual |
| Testes | pytest + TestClient | igual |
| Container | Docker `linux/arm64` | igual — mantido como caminho alternativo |
| Cloud | OCI Compute Ampere A1 | **Streamlit Community Cloud** (OCI documentada como alternativa) |
| Notebook | Colab reutilizando `src/` | igual |

Os identificadores dos modelos ficam em variáveis de ambiente e devem ser
confirmados antes de cada deploy com `python -m src.check_models`. Não usar o SDK
legado `google-generativeai` nem `RetrievalQA` / `ConversationalRetrievalChain`.

### Duas decisões que merecem destaque

- **Persistência sem pickle.** O índice é gravado como FAISS binário + JSON Lines
  + manifesto, e não com o `save_local` do LangChain, que exige
  `allow_dangerous_deserialization=True` na recarga. O processo que lê o índice
  não é o mesmo que o gerou.
- **Citação verificada.** O modelo devolve os `chunk_id` que usou; a aplicação
  descarta identificadores que não estejam entre os trechos realmente
  recuperados. Uma afirmação que sobre sem nenhuma fonte válida é convertida em
  recusa, em vez de ser entregue sem citação.

## 4. Arquitetura da solução

O processamento é separado em dois fluxos para não recriar embeddings a cada
inicialização.

### 4.1. Ingestão offline

```text
data/documento.pdf
        │
        ▼
pypdf                       metadados: arquivo e página
        │
        ▼
RecursiveCharacterTextSplitter   metadados: chunk_id e hash do documento
        │
        ▼
Gemini Embeddings
        │
        ▼
storage/faiss/  →  index.faiss + chunks.jsonl + manifest.json
```

Executada explicitamente:

```bash
python -m src.ingest [--force]
```

O comando valida a extração do PDF, descarta chunks vazios, preserva metadados e
substitui o índice somente após concluir com sucesso (diretório temporário +
troca atômica). Alterações no documento, no modelo de embeddings ou no chunking
são detectadas pelo manifesto e exigem nova indexação.

**O índice é versionado no repositório.** Essa é a diferença operacional que o
pivô para o Streamlit Cloud trouxe: sem índice commitado, cada cold start da
plataforma reindexaria os 74 trechos e consumiria cota de embeddings. Com o
índice no repositório, o boot é apenas leitura de arquivo.

### 4.2. Consulta online

```text
pergunta (chat Streamlit ou POST /perguntar)
        │
        ▼
validação (e, na API, autenticação + rate limit)
        │
        ▼
embedding da pergunta → busca por similaridade no FAISS (top-k)
        │
        ▼
pergunta + chunks recuperados + prompt restritivo
        │
        ▼
Gemini → JSON → validação dos chunk_ids citados → resposta + fontes
```

Parâmetros, validados pelo conjunto de avaliação:

| Parâmetro | Ponto de partida | Valor atual |
|---|---:|---:|
| `chunk_size` | 1.000 | 1.000 |
| `chunk_overlap` | 150 | 150 |
| `k` | 4 | **10** — ver Fase 5 |
| temperatura | 0 | 0 (ignorada pelo `flash-lite`) |
| tamanho máx. da pergunta | 1.000 | 1.000 |
| timeout do provedor | 30 s | 30 s |

### 4.3. Dois pontos de entrada sobre o mesmo núcleo

```text
                    ┌──────────────────┐
app.py (Streamlit) ─┤                  │
                    │  src/service.py  ├─→ RagService → FAISS + Gemini
src/main.py (API) ──┤  build_rag_...   │
                    └──────────────────┘
```

**Desvio consciente do plano original.** A Fase 9 de 31/07 previa que o Streamlit
fosse um cliente HTTP da API e nunca acessasse FAISS, o PDF ou a chave do Gemini
diretamente. Com a API não implantada, essa arquitetura exigiria publicar duas
aplicações — uma delas na infraestrutura que justamente travou. A interface passou
a consumir `RagService` no mesmo processo.

O que se ganha: um único deploy, sem latência de rede entre as camadas e sem uma
segunda superfície pública para proteger. O que se perde: a chave do Gemini agora
vive no processo que serve a interface, e a interface **não herda a autenticação
nem o rate limiting da API** — um app público consome a cota da chave conforme o
uso de terceiros. Limitação registrada no README; mitigação em §10.

O que **não** se aceitou foi duplicar o pipeline. A tentação era escrever um
`loader.py` + `agent.py` simplificados para o Streamlit; isso foi descartado
porque produzia um segundo RAG sem citação de fonte, sem guardrail de recusa, sem
retry de cota e com `k=4`. `src/service.py` existe para que os dois pontos de
entrada partam exatamente do mesmo núcleo.

## 5. Contrato da API

### `GET /health`

Informa se a aplicação iniciou e se o índice está carregado. Não chama o LLM.
Retorna 200 apenas quando índice e clientes do Gemini estão prontos; caso
contrário 503 com `status: degraded` e a lista do que falta.

```json
{
  "status": "ok",
  "indice_carregado": true,
  "documento": "...pdf",
  "trechos_indexados": 74,
  "detalhes": []
}
```

### `POST /perguntar`

Cabeçalho `X-API-Key: <DEMO_API_KEY>`.

```json
{ "pergunta": "Qual é o prazo descrito no documento?" }
```

```json
{
  "resposta": "O prazo informado é de ...",
  "fontes": [
    { "arquivo": "documento.pdf", "pagina": 12, "trecho": "...", "chunk_id": "..." }
  ]
}
```

Quando o contexto recuperado não sustenta a resposta, o corpo declara que a
informação não foi encontrada e `fontes` vem vazio. Códigos: 401 (chave), 422
(entrada), 429 (limite), 502 (provedor), 503 (índice/credencial), 504 (timeout).
Nenhum expõe segredos ou stack trace.

## 6. Segurança e operação mínimas

- Manter `GOOGLE_API_KEY` e `DEMO_API_KEY` somente em variáveis de ambiente ou
  em `st.secrets`; versionar apenas `.env.example` e `secrets.toml.example`.
- Incluir `.env` e `.streamlit/secrets.toml` em `.gitignore` e `.dockerignore`.
- Nunca copiar segredos para a imagem Docker nem registrá-los em logs.
- Limitar o tamanho da entrada; aplicar rate limiting no endpoint da API.
- Tratar o contexto recuperado como dado, não como instrução: o prompt manda
  ignorar ordens embutidas no documento.
- Validar as fontes citadas contra os trechos realmente recuperados.
- Executar o container com usuário não-root e política de reinício.
- Registrar horário, identificador da requisição, latência e tipo do erro — sem
  chaves e sem o corpo da pergunta.
- Em produção, executar Uvicorn sem `--reload`.
- Antes de tornar o repositório público (exigência do free tier), confirmar a
  autorização de redistribuição do PDF **e do texto dos trechos**, que fica
  versionado em `chunks.jsonl`.

## 7. Plano de execução por fases

### Fase 1 — Documento e critérios de aceite (1h) — ✅ concluída

- Selecionar um PDF textual, público ou autorizado.
- Confirmar que o texto e os números de página são extraídos.
- Registrar origem, licença, versão e justificativa no README.
- Criar pelo menos 12 perguntas com resposta e fonte esperadas: 5 diretas, 3
  paráfrases, 2 multi-trecho, 2 fora do escopo.

**Entregáveis:** documento em `data/` e `tests/fixtures/evaluation.json`.

### Fase 2 — Estrutura da aplicação (1h) — ✅ concluída

- Ambiente Python 3.12, dependências fixadas e compatíveis.
- Configuração central validada por variáveis de ambiente.
- `.env.example`, `.gitignore`, `.dockerignore`, módulos e testes.

**Entregável:** aplicação inicial executável, com `/health` e testes básicos.

### Fase 3 — Ingestão e persistência (1h30–2h) — ✅ concluída

- Carregar o PDF preservando arquivo e página nos metadados.
- Dividir o texto, criar `chunk_id`, descartar conteúdo vazio.
- Gerar embeddings e persistir o índice FAISS.
- Salvar manifesto com hash, modelos e parâmetros.
- Validar que o índice carrega em um novo processo.

**Entregável:** `python -m src.ingest` reproduzível e índice carregável.

### Fase 4 — RAG e API (2h–3h) — ✅ concluída

- Retriever e composição RAG de duas etapas.
- Prompt que usa apenas o contexto, não inventa, ignora instruções do documento,
  responde em português e associa a resposta às fontes.
- Contratos de `/health` e `/perguntar`, autenticação, limites, timeout e erros.
- Testes com LLM e embeddings simulados.

**Entregável:** API testável por `curl`, sem chamadas reais nos testes.

### Fase 5 — Avaliação e ajustes (1h30–2h) — ⚠️ parcial

- Executar o conjunto de perguntas contra a aplicação real.
- Registrar resposta, fontes, latência e resultado de cada caso.
- Ajustar `chunk_size`, overlap e `k` apenas com base nos resultados.

**Critérios mínimos de aceite:**

| Critério | Mínimo |
|---|---:|
| Fonte correta nas perguntas respondíveis | 90% |
| Resposta correta nas perguntas respondíveis | 85% |
| Citação em respostas que afirmam informação do documento | 100% |
| Recusa correta nas perguntas fora do escopo | 100% |
| Respostas 5xx durante a avaliação normal | 0 |
| Testes automatizados aprovados | todos |

**O que a execução encontrou e o que foi corrigido:**

- *Resposta do modelo era descartada.* O `flash` devolve conteúdo em blocos e
  inclui o raciocínio entre eles; a concatenação quebrava o JSON. Blocos de
  raciocínio passaram a ser ignorados e o JSON é localizado com o decodificador,
  não com `{.*}`.
- *A avaliação não terminava.* Sem backoff, o primeiro 429 derrubava os casos
  seguintes. Há retry exponencial que respeita o `retryDelay` do servidor e uma
  pausa entre casos.
- *`k=4` era baixo demais.* Apenas 7 dos 10 casos respondíveis tinham todas as
  páginas necessárias entre os trechos recuperados. Com `k=10` são 9 de 10.

**Pendência:** falta uma corrida completa dos 12 casos. A última parou por cota
diária de embeddings (1000/dia) — os 429 registrados em `docs/evaluation.md` são
a causa do “reprovado” atual, não uma queda de qualidade. Repetir
`python -m src.evaluate` num dia com cota disponível.

**Limitação conhecida:** o caso `d01` deve continuar falhando. A pergunta pede um
número cujo trecho existe na página 4, mas fica em 13º no ranking: o chunk mistura
a frase com descrições de fluxo e a similaridade densa dilui o termo literal.
Subir `k` para 14 resolveria o caso, mas seria ajustar o parâmetro ao ranking de
um caso do próprio conjunto de avaliação. A correção adequada é busca híbrida,
fora do escopo do MVP.

### Fase 6 — Notebook de demonstração (30min–1h) — ✅ concluída

- Notebook curto que instala dependências, pede a chave com `getpass` e
  **reutiliza os módulos de `src/`**, sem uma segunda implementação.
- Demonstra uma pergunta respondível e uma fora do escopo.

**Entregável:** `notebooks/prototipo.ipynb` funcional no Colab.

### Fase 7 — Imagem Docker (2h–4h) — ✅ concluída

- Imagem multi-stage, usuário não-root, filesystem somente leitura, health check.
- Build validado em `linux/amd64` (542 MB) e `linux/arm64` (111 MB comprimidos).
- Container validado em execução: `/health` com os 74 trechos, `POST /perguntar`
  devolvendo 401 sem chave e 200 com chave.

**Entregável:** imagem construída nas duas arquiteturas e container validado.

> O deploy da imagem em VM da OCI (roteiro em `deploy/oci/README.md`) **não foi
> executado**: exige tenancy, credenciais e autorização para criar recursos, e a
> tentativa travou em rede/configuração. Mantido como caminho alternativo.

### Fase 8 — Interface Streamlit (2h–4h) — ✅ concluída

- `app.py` como camada fina sobre `RagService`, sem duplicar RAG, ingestão, FAISS
  ou chamadas ao Gemini.
- Chat com histórico de sessão, fontes com página e `chunk_id` em expansor, e
  barra lateral com o manifesto do índice e os modelos configurados.
- Mensagens específicas para índice ausente, chave não configurada, timeout e
  falha do provedor — nunca stack trace na tela.
- `GOOGLE_API_KEY` por `st.secrets` (Cloud) ou `.env` (local). Os segredos são
  repassados ao ambiente antes do primeiro `get_settings()`, de modo que
  `Settings` continua lendo apenas do ambiente.

**Critérios de aceite:** a interface responde com as fontes, não expõe segredos
no código ou na tela e continua funcionando após reinício do serviço.

**Entregável:** aplicação validada localmente — índice com 74 trechos, resposta
correta com citação de página e recusa correta fora do escopo.

### Fase 9 — Deploy no Streamlit Community Cloud (30min–1h) — ⬜ pendente

1. Repositório público no GitHub com `requirements.txt` e `storage/faiss/`
   commitados; `.env` e `secrets.toml` fora.
2. Em [share.streamlit.io](https://share.streamlit.io), conectar o GitHub e criar
   o app apontando `app.py`.
3. Em **Advanced settings**, escolher Python **3.12** ou **3.13**. Não usar 3.11.
4. Em **Settings → Secrets**, adicionar `GOOGLE_API_KEY`. `DEMO_API_KEY` não é
   necessária: protege apenas a API HTTP.
5. Aguardar o build e validar a URL pública.
6. Registrar link e screenshot no README.

**Entregável:** agente acessível publicamente + evidência no README.

### Fase 10 — Documentação final (1h) — ⚠️ parcial

- README com arquitetura, documento, setup, ingestão, execução, testes, exemplos
  reais, deploy, segurança e limitações. ✅
- Link público e screenshot. ⬜ depende da Fase 9.
- Conferir licenças, organização do repositório e arquivos ignorados. ✅
- Executar os testes e os comandos documentados em ambiente limpo. ✅

## 8. Cronograma

| Etapa | Estimado | Situação |
|---|---:|---|
| Documento e critérios de aceite | 1h | concluída |
| Estrutura da aplicação | 1h | concluída |
| Ingestão e persistência | 1h30–2h | concluída |
| RAG e API | 2h–3h | concluída |
| Avaliação e ajustes | 1h30–2h | parcial — falta corrida completa |
| Notebook de demonstração | 30min–1h | concluída |
| Imagem Docker | 2h–4h | concluída |
| Interface Streamlit | 2h–4h | concluída |
| Deploy no Streamlit Cloud | 30min–1h | pendente |
| Documentação final | 1h | parcial — falta link/screenshot |
| **Total do MVP** | **13h–20h** | |

## 9. Estrutura do repositório

```text
challenge-alura-agente/
├── app.py                      # interface Streamlit (entrypoint do deploy)
├── data/                       # documento de referência
├── deploy/oci/                 # roteiro de implantação alternativo
├── docs/
│   └── evaluation.md           # relatório de avaliação
├── notebooks/
│   └── prototipo.ipynb         # demonstração no Colab
├── src/
│   ├── config.py               # configuração validada
│   ├── documents.py            # leitura do PDF e chunking
│   ├── vectorstore.py          # índice FAISS, manifesto e troca atômica
│   ├── providers.py            # clientes Gemini atrás de protocolos
│   ├── ingest.py               # PDF → chunks → FAISS
│   ├── rag.py                  # recuperação e geração fundamentada
│   ├── service.py              # composição compartilhada Streamlit/API
│   ├── schemas.py              # contratos Pydantic
│   ├── evaluate.py             # avaliação reproduzível
│   ├── check_models.py         # conferência dos modelos configurados
│   └── main.py                 # API FastAPI
├── storage/faiss/              # índice versionado, consumido pelo deploy
├── tests/                      # testes e casos de avaliação
├── .streamlit/
│   └── secrets.toml.example
├── .env.example
├── compose.yaml
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## 10. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Documento sem autorização, com dados pessoais ou confidenciais | Usar documento público ou autorizado; registrar origem/licença. O repositório público expõe também o texto dos trechos em `chunks.jsonl` |
| PDF digitalizado ou extração incorreta | Validar texto e páginas na Fase 1; trocar o documento em vez de incluir OCR |
| Respostas alucinadas | Prompt restritivo, fontes obrigatórias, conjunto de avaliação e recusa quando o contexto for insuficiente |
| Recuperação de chunks irrelevantes | Avaliar fonte esperada e ajustar chunking e `k` com evidência |
| Reindexação cara ou falha no startup | Ingestão separada, índice versionado e detecção de alteração por manifesto |
| **Cota do free tier do Gemini** | 1000 embeddings/dia e geração variável por modelo. Índice versionado evita reindexar no boot; `flash-lite` tem cota maior que `flash` |
| **Interface pública sem autenticação** | Limitação aceita e documentada. Para exposição prolongada: restringir acesso, adicionar limite por sessão ou desligar o app após a avaliação |
| App “dorme” após inatividade no free tier | Comportamento esperado; o primeiro acesso pode demorar. Informado no README |
| Limite de RAM no free tier | Documento e índice enxutos (74 trechos, ~970 KB); `@st.cache_resource` evita recarga |
| Descontinuação de modelo ou mudança de biblioteca | Dependências fixadas com `==`; `python -m src.check_models` antes de cada deploy |
| Wheel indisponível na versão de Python escolhida | Fixar 3.12/3.13 nas Advanced settings; `numpy==2.5.1` exige ≥3.12 |
| Repositório precisa ser público no free tier | Confirmar a permissão antes do deploy |
| Vazamento da chave Gemini | Segredos apenas em runtime; arquivos ignorados; logs sem valores sensíveis |
| Busca puramente densa perde termo literal | Limitação conhecida (caso `d01`). Busca híbrida resolveria; fora do escopo |
| Incompatibilidade do FAISS com Ampere A1 | Validado `linux/arm64` antes do deploy alternativo |
| Falta de capacidade Always Free na OCI | Motivo do pivô. Streamlit Cloud não depende de capacidade de VM |

## 11. Definição de pronto

- [x] Documento autorizado, justificativa e origem documentados.
- [x] Ingestão separada, idempotente e com índice persistido.
- [x] Respostas baseadas no documento e acompanhadas de fontes.
- [x] Perguntas fora do escopo recusadas corretamente.
- [x] Contrato da API e tratamento de erros documentados.
- [x] Segredos ausentes do código, da imagem e do histórico Git.
- [x] Testes automatizados aprovados.
- [ ] Critérios da avaliação aprovados numa corrida completa dos 12 casos.
- [x] Notebook reutiliza o código da aplicação.
- [x] Imagem Docker validada na arquitetura de destino.
- [x] Interface Streamlit funcionando sem duplicar o pipeline.
- [ ] Aplicação acessível publicamente por URL.
- [ ] README com link e screenshot do deploy.

## 12. Próximos passos imediatos

1. Criar o app no Streamlit Community Cloud e configurar `GOOGLE_API_KEY`.
2. Validar a URL pública e registrar link + screenshot no README.
3. Repetir `python -m src.evaluate` num dia com cota disponível e atualizar
   `docs/evaluation.md`.

## 13. Evoluções pós-MVP

Dependem do MVP estável e do deploy da Fase 9 validado.

### 13.1. Upload e indexação de PDFs pelo usuário (4h–8h)

Cada upload cria um índice isolado, sem substituir o índice atual enquanto a nova
ingestão não terminar com sucesso:

```text
POST /documentos (PDF)
        │
        ▼
validação → armazenamento temporário → extração → embeddings
        │                                    │
        └── status de processamento ◄────────┘
                                             │
                                             ▼
                            storage/documents/<id>/faiss/
```

- `POST /documentos`: um PDF por requisição, `multipart/form-data`, autenticado.
  Resposta `202 Accepted` com `documento_id`, `nome_arquivo` e `status`.
- Validar extensão, assinatura `%PDF-`, tamanho máximo, número de páginas e texto
  extraível **antes** de consumir a API de embeddings.
- Gerar `documento_id` interno e calcular SHA-256; nunca usar o nome enviado pelo
  usuário como caminho.
- Indexar fora do ciclo da requisição, com status `processing` / `ready` /
  `error`, diretório temporário e troca atômica.
- `GET /documentos/{documento_id}`: hash, páginas, data de indexação e mensagem
  segura em caso de erro, sem stack trace.
- `POST /perguntar` aceita `documento_id`; rejeita documentos em processamento ou
  com falha. O campo permanece opcional para consultar o documento do MVP.
- Definir retenção, cota de disco e limpeza de temporários.
- Atualizar o Streamlit para enviar o PDF, acompanhar o status e habilitar a
  pergunta apenas quando o documento estiver `ready`.
- Testes para arquivo inválido, limite de tamanho, PDF duplicado, falha de
  ingestão, isolamento entre documentos e consulta antes da conclusão.

**Critérios de aceite:** um usuário autenticado envia um PDF, acompanha o
processamento e faz perguntas respondidas apenas com os trechos daquele
documento. Uma falha não pode substituir um índice válido nem deixar o sistema
consultando outro documento.

> No MVP atual o upload foi deliberadamente **removido** da interface: gravar em
> `data/` no Streamlit Cloud usa filesystem efêmero e compartilhado, limpar o
> cache afeta todas as sessões, e cada envio dispararia uma reindexação completa
> contra a cota diária. O caminho correto é este endpoint, com índice isolado.

### 13.2. Persistência vetorial em banco dedicado

Migração do FAISS em disco para um banco vetorial (Qdrant recomendado), com
filtro por `document_id`, backup e reindexação controlada. Plano detalhado em
[PLANEJAMENTO_PERSISTENCIA.md](PLANEJAMENTO_PERSISTENCIA.md).

### 13.3. Outras melhorias

- Busca híbrida (densa + termos) para resolver casos como o `d01`.
- Histórico de conversa persistente entre sessões.
- Monitoramento de custo e uso da API do LLM.

## 14. Referências técnicas

- [LangChain — Retrieval e arquiteturas RAG](https://docs.langchain.com/oss/python/deepagents/retrieval)
- [LangChain — Integração com Google Gemini](https://docs.langchain.com/oss/python/integrations/providers/google)
- [Google — SDKs recomendados para Gemini](https://ai.google.dev/gemini-api/docs/libraries)
- [Google — Embeddings Gemini](https://ai.google.dev/gemini-api/docs/embeddings)
- [Streamlit — Deploy no Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud)
- [Streamlit — Secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- [Oracle — Recursos OCI Always Free](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)
