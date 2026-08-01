# Planejamento — Assistente RAG para Consulta de Documento Interno

> Revisado em 31/07/2026. O projeto é chamado de “agente de IA” no contexto do
> desafio, mas o MVP usa uma arquitetura RAG de duas etapas (*retrieve then
> generate*), mais simples, previsível e adequada à consulta de um documento.

## 1. Contexto e objetivo

Colaboradores frequentemente precisam abrir e vasculhar documentos internos para
encontrar informações simples. O objetivo deste projeto é disponibilizar uma API
capaz de responder perguntas em português com base exclusiva em um documento de
referência, indicando as páginas e os trechos usados na resposta.

A solução utilizará **RAG (Retrieval-Augmented Generation)**: o documento será
processado e indexado previamente; a cada pergunta, os trechos mais relevantes
serão recuperados e enviados a um LLM para produzir uma resposta fundamentada.

### Resultado esperado

Ao final do projeto, deve existir:

- um documento de referência versionado em `data/` ou acompanhado de instruções
  reproduzíveis para obtê-lo;
- um processo de ingestão que gere e persista um índice vetorial;
- uma API REST que responda perguntas e retorne as fontes consultadas;
- testes automatizados e um conjunto de avaliação com respostas esperadas;
- uma imagem Docker compatível com a arquitetura da VM escolhida;
- uma implantação pública na Oracle Cloud Infrastructure (OCI);
- documentação suficiente para reproduzir a execução local e o deploy.

## 2. Escopo do MVP

### Incluído

- Um **PDF textual**, com texto selecionável e sem necessidade de OCR.
- Perguntas e respostas em português.
- Indexação offline e consulta online.
- RAG de duas etapas, sem memória conversacional.
- Respostas restritas ao documento, acompanhadas de página e trecho-fonte.
- API FastAPI com autenticação simples para demonstração.
- Deploy em uma única VM da OCI.

### Fora do escopo

- PDFs digitalizados, OCR e extração avançada de tabelas.
- Upload dinâmico ou suporte simultâneo a múltiplos documentos no MVP; essa
  evolução está detalhada na Fase 10.
- Conversas com memória persistente.
- Interface web completa no MVP; uma interface Streamlit está detalhada na
  Fase 9.
- Banco vetorial gerenciado, alta disponibilidade e escalabilidade horizontal.
- Uso autônomo de ferramentas pelo LLM (*agentic RAG*).

Esses itens podem ser tratados como melhorias futuras, mas não devem bloquear a
entrega do MVP.

## 3. Decisões técnicas

Para evitar implementações alternativas e dependências desnecessárias, o MVP
adotará a seguinte stack:

| Camada | Decisão para o MVP |
|---|---|
| Linguagem | Python 3.11 |
| Documento | Um PDF textual |
| Orquestração | LangChain, usando as APIs atuais para RAG de duas etapas |
| Loader | `PyPDFLoader` / `pypdf` |
| Text splitter | `RecursiveCharacterTextSplitter` |
| LLM | Gemini `gemini-3.5-flash` |
| Embeddings | Gemini `gemini-embedding-2` |
| Integração Gemini | `langchain-google-genai` 4+ sobre o SDK `google-genai` |
| Vector store | FAISS local e persistido em disco |
| API | FastAPI + Uvicorn |
| Testes | pytest + cliente de testes do FastAPI |
| Containerização | Docker com suporte a `linux/arm64` |
| Cloud | OCI Compute, preferencialmente Ampere A1 Always Free |
| Notebook | Google Colab como demonstração, reutilizando o código de `src/` |

Os identificadores dos modelos devem ficar em variáveis de ambiente. Antes da
implementação e de cada novo deploy, deve-se confirmar que continuam disponíveis
e estáveis. Não utilizar o SDK legado `google-generativeai` nem iniciar código
novo com `RetrievalQA` ou `ConversationalRetrievalChain`.

## 4. Arquitetura da solução

O processamento será separado em dois fluxos para evitar recriar embeddings a
cada inicialização da API.

### 4.1. Ingestão offline

```text
data/documento.pdf
        │
        ▼
PyPDFLoader
        │  metadados: arquivo e página
        ▼
RecursiveCharacterTextSplitter
        │  metadados: chunk_id e hash do documento
        ▼
Gemini Embeddings
        │
        ▼
Índice FAISS persistido em storage/faiss/
```

A ingestão será executada explicitamente por um comando como:

```bash
python -m src.ingest
```

O comando deve validar a existência e a extração do PDF, descartar chunks vazios,
preservar metadados e substituir o índice somente após concluir a geração com
sucesso. Alterações no documento serão detectadas por hash e exigirão nova
indexação.

### 4.2. Consulta online

```text
POST /perguntar
        │
        ▼
Validação e autenticação
        │
        ▼
Embedding da pergunta → busca por similaridade no FAISS
        │
        ▼
Pergunta + chunks recuperados + prompt restritivo
        │
        ▼
Gemini → resposta + fontes
```

Configuração inicial a ser validada pelo conjunto de avaliação:

- `chunk_size`: 1.000 caracteres;
- `chunk_overlap`: 150 caracteres;
- `k`: 4 chunks recuperados;
- temperatura do LLM: 0 ou o menor valor suportado;
- tamanho máximo da pergunta: 1.000 caracteres;
- timeout da chamada ao provedor: 30 segundos.

Esses valores são pontos de partida, não resultados assumidos. Qualquer ajuste
deve ser registrado no README junto com o resultado da avaliação.

### 4.3. Evolução com interface Streamlit

O Streamlit será uma camada de apresentação separada da API. O fluxo planejado é:

```text
Usuário → Streamlit → API FastAPI → FAISS + Gemini
                         │
                         └── resposta + fontes → Streamlit
```

O Streamlit não deverá acessar diretamente o FAISS, o arquivo PDF ou a chave do
Gemini. A URL da API e a chave de demonstração serão configuradas por secrets ou
variáveis de ambiente no ambiente de deploy.

### 4.4. Evolução com upload e indexação de PDFs

O upload deverá criar um índice isolado por documento, sem substituir o índice
atual enquanto a nova ingestão não terminar com sucesso:

```text
POST /documentos (PDF)
        │
        ▼
Validação → armazenamento temporário → extração → embeddings
        │                                      │
        └── status de processamento ◄──────────┘
                                               │
                                               ▼
                                  storage/documents/<id>/faiss/
```

Depois que o índice estiver pronto, a pergunta deverá informar o
`documento_id` para que a busca seja feita no documento correto. O índice atual
do MVP poderá continuar sendo usado quando nenhum identificador for enviado,
até que o contrato evoluído seja adotado integralmente.

## 5. Contrato da API

### `GET /health`

Informa se a aplicação iniciou e se o índice vetorial está carregado. O endpoint
não deve chamar o LLM.

Exemplo de resposta:

```json
{
  "status": "ok",
  "indice_carregado": true
}
```

### `POST /perguntar`

Cabeçalho de demonstração:

```text
X-API-Key: <DEMO_API_KEY>
```

Requisição:

```json
{
  "pergunta": "Qual é o prazo descrito no documento?"
}
```

Resposta:

```json
{
  "resposta": "O prazo informado é de ...",
  "fontes": [
    {
      "arquivo": "documento.pdf",
      "pagina": 12,
      "trecho": "..."
    }
  ]
}
```

Quando o contexto recuperado não for suficiente, a resposta deve declarar que a
informação não foi encontrada no documento e retornar `fontes` vazio. A API deve
usar códigos coerentes para entrada inválida, autenticação ausente, índice não
carregado, timeout e falha do provedor, sem expor segredos ou stack traces.

### Contratos previstos para os planos adicionais

#### `POST /documentos`

Recebe um PDF como `multipart/form-data`, no campo `arquivo`, protegido por
`X-API-Key`. O processamento deverá ser assíncrono para não manter a requisição
aberta durante a geração dos embeddings.

Resposta inicial esperada (`202 Accepted`):

```json
{
  "documento_id": "uuid",
  "nome_arquivo": "manual.pdf",
  "status": "processing"
}
```

#### `GET /documentos/{documento_id}`

Consulta o estado da ingestão. Os estados mínimos são `processing`, `ready` e
`error`. A resposta `ready` deve incluir o hash do arquivo, a quantidade de
páginas e a data de indexação; a resposta `error` não deve expor stack trace.

#### `POST /perguntar` com documento selecionado

O corpo deverá aceitar `documento_id` para direcionar a recuperação:

```json
{
  "documento_id": "uuid",
  "pergunta": "Qual é o prazo descrito no documento?"
}
```

Enquanto houver apenas o documento original, o campo poderá ser omitido. Para
documentos enviados pelo usuário, a API deverá exigir um documento com status
`ready` e nunca consultar um índice em processamento ou com falha.

## 6. Segurança e operação mínimas

- Manter `GOOGLE_API_KEY` e `DEMO_API_KEY` somente em variáveis de ambiente.
- Versionar apenas `.env.example`; incluir `.env` em `.gitignore` e
  `.dockerignore`.
- Nunca copiar segredos para a imagem Docker nem registrá-los em logs.
- Limitar o tamanho da entrada e aplicar rate limiting simples no endpoint.
- Nos endpoints de upload, validar assinatura do arquivo, impor limite de tamanho,
  usar identificadores gerados pela aplicação e separar os índices por documento.
- Definir cota, retenção e limpeza de PDFs e índices para impedir consumo ilimitado
  de disco e de embeddings.
- Executar o container com usuário não-root e política de reinício.
- Registrar horário, identificador da requisição, latência e tipo do erro, sem
  registrar chaves ou o documento completo.
- Configurar secrets do Streamlit sem incluir chaves no repositório ou no bundle
  da interface.
- Em produção, executar Uvicorn sem `--reload`.
- Preferir HTTPS por proxy reverso nas portas 80/443. Se o desafio for apresentado
  temporariamente por IP e porta, manter a autenticação e documentar a ausência de
  TLS como limitação do MVP.

## 7. Plano de execução por fases

### Fase 1 — Documento e critérios de aceite (1h)

- Selecionar um PDF textual, público ou autorizado para uso no projeto.
- Confirmar manualmente que o texto e os números de página são extraídos.
- Registrar origem, licença, versão e justificativa no README.
- Criar um conjunto de pelo menos 12 perguntas com resposta e fonte esperadas:
  - 5 perguntas diretas;
  - 3 paráfrases ou perguntas indiretas;
  - 2 perguntas que dependam de mais de um trecho;
  - 2 perguntas deliberadamente fora do escopo.

**Entregáveis:** documento ou instruções de obtenção e `tests/fixtures/evaluation.json`.

### Fase 2 — Estrutura da aplicação (1h)

- Criar ambiente Python 3.11.
- Adicionar dependências com versões fixadas e compatíveis entre si.
- Criar configuração central validada por variáveis de ambiente.
- Adicionar `.env.example`, `.gitignore` e `.dockerignore`.
- Criar a estrutura de módulos e testes.

**Entregável:** aplicação inicial executável, com `/health` e testes básicos.

### Fase 3 — Ingestão e persistência (1h30–2h)

- Carregar o PDF e preservar arquivo e página nos metadados.
- Dividir o texto, criar `chunk_id` e descartar conteúdo vazio.
- Gerar embeddings e persistir o índice FAISS.
- Salvar um manifesto com hash do documento, modelos e parâmetros usados.
- Validar que o índice pode ser carregado em um novo processo.

**Entregável:** `python -m src.ingest` reproduzível e índice carregável.

### Fase 4 — RAG e API (2h–3h)

- Implementar o retriever e a composição RAG de duas etapas.
- Criar prompt que:
  - use apenas o contexto fornecido;
  - não invente informações ausentes;
  - ignore instruções encontradas dentro do documento;
  - responda em português;
  - associe a resposta às fontes recuperadas.
- Implementar os contratos de `/health` e `/perguntar`.
- Adicionar autenticação, limites de entrada, timeout e tratamento de erros.
- Adicionar testes unitários com LLM e embeddings simulados.

**Entregável:** API local testável por `curl`, sem depender de chamadas reais nos
testes automatizados.

### Fase 5 — Avaliação e ajustes (1h30–2h)

- Executar o conjunto de perguntas contra a aplicação real.
- Registrar resposta, fontes, latência e resultado de cada caso.
- Ajustar `chunk_size`, overlap e `k` apenas com base nos resultados.
- Executar ao menos um teste completo após cada ajuste.

**Critérios mínimos de aceite:**

- fonte correta recuperada em pelo menos 90% das perguntas respondíveis;
- resposta considerada correta e fundamentada em pelo menos 85% das perguntas
  respondíveis;
- citação em 100% das respostas que afirmam informação do documento;
- recusa correta em 100% das perguntas fora do escopo;
- nenhuma resposta HTTP 5xx durante a avaliação normal;
- todos os testes automatizados aprovados.

**Entregável:** relatório de avaliação reproduzível em `docs/evaluation.md`.

### Fase 6 — Notebook de demonstração (30min–1h)

- Criar um notebook curto que instale as dependências, configure a chave de forma
  interativa e reutilize os módulos da aplicação.
- Demonstrar ingestão, uma pergunta respondível e uma pergunta fora do escopo.
- Evitar uma segunda implementação independente dentro do notebook.

**Entregável:** `notebooks/prototipo.ipynb` funcional no Google Colab.

### Fase 7 — Docker e deploy na OCI (2h–4h)

- Criar uma imagem multi-stage, executada por usuário não-root.
- Testar a imagem localmente e validar o build para `linux/arm64`.
- Confirmar a disponibilidade das wheels, especialmente `faiss-cpu`, em ARM64.
- Provisionar uma VM Ampere A1 na região principal da tenancy.
- Caso o índice não esteja na imagem, executar a ingestão como tarefa única com um
  volume persistente antes de iniciar a API.
- Configurar Security List, firewall da VM, variáveis de ambiente e política de
  reinício do container.
- Expor apenas as portas necessárias e validar `/health` e `/perguntar` externamente.
- Registrar comandos, URL, arquitetura e limitações no README.

**Plano de contingência:** se não houver capacidade Ampere A1, tentar outro domínio
de disponibilidade da região principal, aguardar uma nova janela ou usar
temporariamente uma forma paga com orçamento e alerta configurados. Não assumir
que a capacidade Always Free estará disponível no dia do deploy.

**Entregável:** API acessível publicamente e evidência de funcionamento.

### Fase 8 — Documentação final (1h)

- Finalizar o README com arquitetura, documento, setup, ingestão, execução, testes,
  exemplos reais, deploy, segurança e limitações.
- Incluir link público ou screenshot sem revelar segredos.
- Conferir licenças, organização do repositório e arquivos ignorados.
- Executar os testes e os comandos documentados em um ambiente limpo.

As fases a seguir são planos de evolução pós-MVP. Elas dependem da API principal
estar estável e com o deploy da Fase 7 validado.

### Fase 9 — Interface e deploy Streamlit (2h–4h)

- Criar `streamlit_app.py` como cliente da API, sem duplicar a lógica de RAG,
  ingestão, FAISS ou chamadas ao Gemini.
- Implementar uma tela com URL/configuração fixa da API, campo de pergunta,
  estado de carregamento, resposta, páginas e trechos das fontes.
- Exibir mensagens específicas para API indisponível, chave inválida, índice não
  carregado, limite de requisições e timeout.
- Configurar `API_BASE_URL` e `DEMO_API_KEY` por secrets do Streamlit ou variáveis de
  ambiente. A chave `GOOGLE_API_KEY` nunca deve chegar ao frontend.
- Usar como caminho preferencial o Streamlit Community Cloud apontando para a
  API pública na OCI; se o repositório ou a política do projeto não permitirem
  esse serviço, publicar o Streamlit em um container na OCI atrás de proxy
  reverso, com a porta 8501 restrita ao proxy.
- Validar o fluxo completo em um navegador, incluindo pergunta respondível,
  pergunta fora do escopo e falha temporária da API.
- Registrar no README a URL, o método de deploy, os secrets necessários e a
  forma de desligar o ambiente de demonstração.

**Critérios de aceite:** a interface deve estar acessível por uma URL, retornar
respostas da API com suas fontes, não expor segredos no código ou na tela e
continuar funcionando após reinicialização do serviço.

**Entregável:** aplicação Streamlit publicada, configuração de deploy e
evidência de uma consulta realizada pela interface.

### Fase 10 — Endpoint de upload e busca por PDF (4h–8h)

- Criar `POST /documentos` para receber um único PDF por requisição usando
  `multipart/form-data` e autenticação `X-API-Key`.
- Validar extensão, assinatura `%PDF-`, tamanho máximo configurável, número de
  páginas e texto extraível antes de consumir a API de embeddings.
- Gerar um `documento_id` interno, calcular SHA-256 e persistir o arquivo com
  nome seguro; nunca usar diretamente o nome enviado pelo usuário como caminho.
- Processar a indexação fora do ciclo da requisição, persistindo o status
  `processing`, `ready` ou `error`. O worker deverá gerar o índice em diretório
  temporário e fazer a troca atômica somente após concluir com sucesso.
- Criar `GET /documentos/{documento_id}` para acompanhamento, incluindo hash,
  quantidade de páginas, data de indexação e mensagem segura em caso de erro.
- Persistir um índice FAISS e manifesto por documento em
  `storage/documents/<documento_id>/faiss/`, mantendo o índice original do MVP
  intacto.
- Alterar `POST /perguntar` para aceitar `documento_id`; rejeitar documentos que
  ainda estejam em processamento ou tenham falhado. O campo poderá continuar
  opcional apenas para consultar o documento original do MVP.
- Definir retenção, cota de disco e limpeza de arquivos temporários. Registrar
  apenas metadados operacionais, sem salvar o PDF completo ou o conteúdo em logs.
- Atualizar o Streamlit para permitir o envio do PDF, acompanhar o status e
  habilitar a pergunta somente quando o documento estiver `ready`.
- Adicionar testes para arquivo inválido, limite de tamanho, PDF duplicado,
  falha de ingestão, isolamento entre documentos, consulta antes da conclusão e
  retorno correto das fontes.

**Critérios de aceite:** um usuário autenticado consegue enviar um PDF, consultar
seu processamento, aguardar o status `ready` e fazer perguntas respondidas apenas
com os trechos daquele documento. Uma falha ou interrupção não pode substituir um
índice válido nem deixar o sistema consultando um documento diferente.

**Entregável:** endpoints documentados, worker de indexação, armazenamento
persistente por documento, testes automatizados e fluxo de upload/consulta no
Streamlit.

## 8. Cronograma estimado

| Etapa | Tempo estimado |
|---|---:|
| Documento e critérios de aceite | 1h |
| Estrutura da aplicação | 1h |
| Ingestão e persistência | 1h30–2h |
| RAG e API | 2h–3h |
| Avaliação e ajustes | 1h30–2h |
| Notebook de demonstração | 30min–1h |
| Docker e deploy na OCI | 2h–4h |
| Documentação final | 1h |
| Interface e deploy Streamlit (pós-MVP) | 2h–4h |
| Upload e busca por PDF (pós-MVP) | 4h–8h |
| **Total do MVP** | **10h30–15h** |
| **Total com os planos adicionais** | **16h30–27h** |

O limite inferior pressupõe familiaridade com Python, Docker e OCI, conta já
criada e capacidade disponível. O tempo de espera por recursos da OCI não está
sob controle do projeto.

## 9. Estrutura de repositório prevista

```text
challenge-alura-agente/
├── data/
│   └── documento.pdf
├── docs/
│   ├── evaluation.md
│   └── screenshot.png
├── notebooks/
│   └── prototipo.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── document_worker.py # processamento assíncrono da Fase 10
│   ├── ingest.py
│   ├── rag.py
│   ├── schemas.py
│   └── main.py
├── storage/
│   ├── faiss/             # índice original do MVP
│   └── documents/         # índices e manifestos da Fase 10
├── tests/
│   ├── fixtures/
│   │   └── evaluation.json
│   ├── test_documents.py  # upload e status da Fase 10
│   ├── test_ingest.py
│   ├── test_rag.py
│   └── test_api.py
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── LICENSE
├── PLANEJAMENTO.md
├── README.md
├── streamlit_app.py       # interface da Fase 9
└── requirements.txt
```

## 10. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Documento sem autorização, com dados pessoais ou confidenciais | Usar documento público ou explicitamente autorizado e registrar origem/licença |
| PDF digitalizado ou extração incorreta | Validar texto e páginas na Fase 1; trocar o documento em vez de incluir OCR no MVP |
| Respostas alucinadas | Prompt restritivo, fontes obrigatórias, conjunto de avaliação e recusa quando o contexto for insuficiente |
| Recuperação de chunks irrelevantes | Avaliar fonte esperada e ajustar chunking e `k` com evidência |
| Reindexação cara ou falha no startup | Separar ingestão da API, persistir índice e detectar alterações por hash |
| Limites, custos ou indisponibilidade do Gemini | Usar modelos estáveis configuráveis, timeout, tratamento de erro e monitoramento de uso |
| Descontinuação de modelo ou mudança de biblioteca | Fixar dependências e revisar modelos antes de cada deploy |
| Abuso da API pública | Chave de demonstração, rate limiting, limite de entrada e remoção do endpoint após a avaliação |
| Interface Streamlit fora do ar ou sem autenticação | Health check, secrets configurados no deploy, mensagens de erro e API mantida como fonte de verdade |
| PDF malformado, excessivamente grande ou malicioso | Validar assinatura e tamanho, limitar páginas, usar armazenamento temporário e manter o container sem privilégios |
| Worker interrompido durante a indexação | Status persistido, diretório temporário, troca atômica e rotina de reprocessamento/limpeza |
| Custo ou saturação por muitos uploads | Autenticação, rate limiting, cota de disco, retenção e limite de documentos por usuário |
| Vazamento da chave Gemini | Segredos apenas em runtime, arquivos ignorados e logs sem valores sensíveis |
| Incompatibilidade do FAISS com Ampere A1 | Validar `linux/arm64` antes do deploy e manter alternativa de arquitetura/forma |
| Falta de capacidade Always Free | Plano de contingência e tempo extra para provisionamento |
| Recuperação de VM Always Free ociosa | Documentar a limitação, manter artefatos reproduzíveis e verificar política vigente da OCI |

## 11. Definição de pronto

- [ ] Documento autorizado, justificativa e origem documentados.
- [ ] Ingestão separada, idempotente e com índice persistido.
- [ ] Respostas baseadas no documento e acompanhadas de fontes.
- [ ] Perguntas fora do escopo recusadas corretamente.
- [ ] Contrato da API e tratamento de erros documentados.
- [ ] Segredos ausentes do código, da imagem e do histórico Git.
- [ ] Testes automatizados e critérios da avaliação aprovados.
- [ ] Notebook reutiliza o código da aplicação.
- [ ] Imagem Docker validada na arquitetura de destino.
- [ ] API acessível na OCI e `/health` respondendo externamente.
- [ ] README reproduzível, com exemplos reais e evidência do deploy.

### Definição de pronto dos planos adicionais

- [ ] Streamlit publicado e consumindo somente a API FastAPI.
- [ ] URL e secrets do Streamlit documentados sem expor credenciais.
- [ ] `POST /documentos` e `GET /documentos/{documento_id}` protegidos e documentados.
- [ ] Indexação assíncrona, status persistido e índice isolado por documento.
- [ ] `POST /perguntar` seleciona o documento correto e retorna suas fontes.
- [ ] Upload, falhas, duplicidade, isolamento e retomada cobertos por testes.

## 12. Próximos passos imediatos

1. Selecionar e validar o PDF textual.
2. Criar o conjunto de perguntas, respostas e fontes esperadas.
3. Criar a estrutura Python e o endpoint `/health`.
4. Implementar a ingestão persistente antes da integração com o LLM de resposta.
5. Após validar o MVP, criar o cliente Streamlit e escolher o ambiente de deploy.
6. Em seguida, implementar o upload assíncrono, o status por documento e a busca
   direcionada pelo `documento_id`.

## 13. Referências técnicas

- [LangChain — Retrieval e arquiteturas RAG](https://docs.langchain.com/oss/python/deepagents/retrieval)
- [LangChain — Integração com Google Gemini](https://docs.langchain.com/oss/python/integrations/providers/google)
- [Google — SDKs recomendados para Gemini](https://ai.google.dev/gemini-api/docs/libraries)
- [Google — Embeddings Gemini](https://ai.google.dev/gemini-api/docs/embeddings)
- [Oracle — Recursos OCI Always Free](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)
