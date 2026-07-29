# Planejamento — Agente de IA para Consulta de Documentos Internos

## 1. Contexto e objetivo

Muitas empresas perdem tempo porque colaboradores precisam abrir e vasculhar documentos internos (PDFs, planilhas, manuais) para encontrar informações simples. O objetivo deste projeto é criar um **agente de IA** que responda perguntas em linguagem natural sobre um documento, eliminando a necessidade de leitura manual.

A solução segue o padrão **RAG (Retrieval-Augmented Generation)**: o conteúdo do documento é indexado em um banco vetorial e, a cada pergunta, os trechos mais relevantes são recuperados e enviados a um LLM para gerar a resposta final.

## 2. Escopo do desafio

| Parte | Descrição |
|---|---|
| 1 | Escolher e processar um documento (PDF ou CSV) |
| 2 | Construir um agente de IA que responda perguntas sobre o documento |
| 3 | Implantar o agente na OCI (Oracle Cloud Infrastructure), acessível publicamente |

## 3. Arquitetura da solução

```
Documento (PDF/CSV)
      │
      ▼
Loader (PyPDFLoader / CSVLoader)
      │
      ▼
Text Splitter (chunking com overlap)
      │
      ▼
Embeddings (Gemini ou OpenAI)
      │
      ▼
Vector Store (FAISS / Chroma)
      │
      ▼
Pergunta do usuário ──► Embedding da pergunta ──► Busca por similaridade
      │
      ▼
Contexto relevante + Prompt ──► LLM (Gemini/GPT via LangChain)
      │
      ▼
Resposta em linguagem natural
```

**Componentes:**
- **Ingestão**: leitura do documento e conversão em texto estruturado (`Document` objects do LangChain).
- **Chunking**: divisão do texto em blocos menores (para caber no contexto do modelo e melhorar a precisão da busca).
- **Indexação**: geração de embeddings e armazenamento em um vector store.
- **Recuperação (Retrieval)**: dado uma pergunta, busca os *k* chunks mais similares semanticamente.
- **Geração (Generation)**: o LLM recebe a pergunta + os chunks recuperados como contexto e gera a resposta.
- **Interface**: inicialmente um script/CLI; depois uma API REST (FastAPI) exposta na OCI.

## 4. Stack tecnológica

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.11+ |
| Orquestração do agente | LangChain |
| Leitura de PDF | pypdf / PyPDFLoader |
| Leitura de CSV | pandas / CSVLoader |
| Embeddings + LLM | Gemini (google-generativeai) ou OpenAI (ChatGPT) |
| Vector Store | FAISS (simples, roda em memória) |
| API | FastAPI + Uvicorn |
| Containerização | Docker |
| Cloud | Oracle Cloud Infrastructure (OCI Compute — VM Always Free) |
| Prototipagem | Google Colab |

## 5. Plano de execução por fases

### Fase 1 — Escolha do documento (~30 min)
- Selecionar um PDF ou CSV com conteúdo real e representativo de um cenário corporativo (ex: manual de política interna, base de produtos, FAQ de RH).
- Justificar a escolha no README (contexto de uso).
- **Entregável**: documento salvo em `/data` no repositório (ou instruções de onde obtê-lo, se não puder ser versionado).

### Fase 2 — Protótipo local no Google Colab (~2-3h)
- Instalar dependências (`langchain`, `pypdf`, `faiss-cpu`, `langchain-google-genai`, etc.).
- Implementar o pipeline de ingestão (loader → splitter → embeddings → vector store).
- Montar a chain de perguntas e respostas (`RetrievalQA` ou `ConversationalRetrievalChain`).
- Criar um prompt customizado que:
  - Restrinja a resposta ao conteúdo do documento.
  - Instrua o modelo a admitir quando não souber a resposta.
- Testar com 8-10 perguntas variadas (diretas, indiretas, fora do escopo) e registrar os resultados.
- **Entregável**: notebook `.ipynb` funcional + lista de perguntas/respostas de teste.

### Fase 3 — Refatoração em aplicação local (~1-2h)
- Modularizar o código:
  - `loader.py` — leitura e processamento do documento
  - `agent.py` — construção da chain e lógica de resposta
  - `main.py` — ponto de entrada (CLI ou API)
- Adicionar API com FastAPI (`POST /perguntar`).
- Gerenciar segredos (chave de API) via `.env` + `python-dotenv`.
- Testar localmente com `uvicorn main:app --reload`.
- **Entregável**: aplicação rodando localmente, testável via `curl`/Postman.

### Fase 4 — Deploy na OCI (~1-2h)
- Criar `Dockerfile` (build da API + dependências).
- Testar a imagem Docker localmente.
- Provisionar uma VM **Always Free** (Ampere A1) na OCI.
- Subir a imagem (via OCIR ou build direto na VM).
- Configurar Security List / firewall para liberar a porta da API.
- Subir o container e validar o acesso público pelo IP da instância.
- Capturar screenshot e/ou anotar o link de acesso.
- **Entregável**: agente acessível publicamente + evidência (link/print) no README.

### Fase 5 — Documentação final (~1h)
- Finalizar o `README.md` com:
  - Descrição da arquitetura
  - Instruções de execução (local e cloud)
  - Exemplos de perguntas e respostas
  - Link/screenshot da aplicação rodando na OCI
  - Limitações conhecidas e melhorias futuras
- Revisar organização do repositório (pastas, nomes de arquivos, `.gitignore`, `requirements.txt`).

## 6. Cronograma estimado

| Etapa | Tempo estimado |
|---|---|
| Escolha do documento | 30 min |
| Protótipo no Colab (RAG funcionando) | 2h – 3h |
| Refatoração em script/API local | 1h – 2h |
| Dockerização | 1h |
| Deploy na OCI | 1h – 2h (variável, depende de troubleshooting de rede/permissões) |
| Documentação (README) | 1h |
| **Total estimado** | **~7h – 10h** |

## 7. Critérios de avaliação (checklist)

- [ ] Aplicação funciona corretamente (responde perguntas com base no documento)
- [ ] Código organizado em módulos claros, com `requirements.txt`
- [ ] README completo: arquitetura, exemplos, instruções, evidência de deploy
- [ ] Agente acessível publicamente na OCI
- [ ] Exemplos de perguntas/respostas demonstram o funcionamento real

## 8. Estrutura de repositório sugerida

```
challenge-alura-agente/
├── data/                  # documento(s) usado(s) (ou instruções de onde obtê-lo)
├── notebooks/
│   └── prototipo.ipynb    # protótipo no Colab
├── src/
│   ├── loader.py
│   ├── agent.py
│   └── main.py
├── Dockerfile
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

## 9. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Custos/limites de API do LLM | Usar tier gratuito (Gemini API free tier) e monitorar uso |
| Complexidade do deploy na OCI | Testar Docker localmente antes; usar VM Always Free para evitar custos |
| Respostas alucinadas pelo LLM | Prompt restritivo + citar trecho fonte + limitar contexto ao retrieval |
| Tempo de configuração de rede na OCI | Reservar tempo extra nessa etapa; seguir tutorial oficial da OCI passo a passo |

## 10. Próximos passos imediatos

1. Definir o documento a ser usado (PDF ou CSV).
2. Criar o notebook de protótipo no Google Colab.
3. Validar o pipeline RAG localmente antes de qualquer deploy.
