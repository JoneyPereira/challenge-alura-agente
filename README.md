# Challenge Alura — Agente de IA para Consulta de Documentos Internos

Agente de inteligência artificial capaz de responder perguntas em linguagem natural sobre documentos internos (PDF ou CSV), eliminando a necessidade de abrir e vasculhar manualmente os arquivos. A solução utiliza a abordagem **RAG (Retrieval-Augmented Generation)** com LangChain e é implantada na **Oracle Cloud Infrastructure (OCI)**.

> 📌 Este README é um template estruturado. Preencha as seções marcadas com `[TODO]` conforme o desenvolvimento avançar.

## Índice

- [Problema e solução](#problema-e-solução)
- [Arquitetura](#arquitetura)
- [Tecnologias utilizadas](#tecnologias-utilizadas)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar localmente](#como-executar-localmente)
- [Exemplos de perguntas e respostas](#exemplos-de-perguntas-e-respostas)
- [Deploy na OCI](#deploy-na-oci)
- [Limitações e melhorias futuras](#limitações-e-melhorias-futuras)
- [Licença](#licença)

## Problema e solução

Colaboradores de empresas gastam horas procurando informações em documentos internos (manuais, políticas, relatórios, planilhas). Este projeto propõe um agente de IA que:

- Lê e processa um documento (PDF ou CSV) escolhido como base de conhecimento.
- Responde perguntas em linguagem natural sobre o conteúdo desse documento.
- Fica disponível publicamente na nuvem, sem exigir que o usuário abra o arquivo original.

**Documento utilizado:** `[TODO: nome/tipo do documento e breve justificativa da escolha]`

## Arquitetura

O agente segue o padrão RAG (Retrieval-Augmented Generation):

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
Embeddings (Gemini / OpenAI)
      │
      ▼
Vector Store (FAISS)
      │
      ▼
Pergunta do usuário ──► Embedding da pergunta ──► Busca por similaridade
      │
      ▼
Contexto relevante + Prompt ──► LLM (via LangChain)
      │
      ▼
Resposta em linguagem natural
```

**Fluxo resumido:**

1. **Ingestão** — o documento é carregado e convertido em texto estruturado.
2. **Chunking** — o texto é dividido em blocos menores para melhorar a precisão da busca semântica.
3. **Indexação** — cada chunk é transformado em um vetor (embedding) e armazenado no vector store (FAISS).
4. **Retrieval** — ao receber uma pergunta, o agente busca os trechos mais relevantes semanticamente.
5. **Geração** — os trechos recuperados + a pergunta são enviados ao LLM, que gera a resposta final em linguagem natural.
6. **Exposição** — o agente é servido via API (FastAPI) e implantado em uma instância na OCI, acessível publicamente.

## Tecnologias utilizadas

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.11+ |
| Orquestração do agente | LangChain |
| Leitura de PDF | pypdf |
| Leitura de CSV | pandas |
| Embeddings + LLM | Gemini (`langchain-google-genai`) |
| Vector Store | FAISS |
| API | FastAPI + Uvicorn |
| Containerização | Docker |
| Cloud | Oracle Cloud Infrastructure (Compute — VM Always Free) |
| Prototipagem | Google Colab |

## Estrutura do repositório

```
challenge-alura-agente/
├── data/                  # documento(s) usado(s) como base de conhecimento
├── notebooks/
│   └── prototipo.ipynb    # protótipo desenvolvido no Google Colab
├── src/
│   ├── loader.py          # leitura e processamento do documento
│   ├── agent.py           # construção da chain RAG (retrieval + LLM)
│   └── main.py            # ponto de entrada da API (FastAPI)
├── Dockerfile
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

## Como executar localmente

### Pré-requisitos

- Python 3.11+
- Uma chave de API válida (Gemini ou OpenAI)

### Passo a passo

```bash
# 1. Clonar o repositório
git clone https://github.com/JoneyPereira/challenge-alura-agente.git
cd challenge-alura-agente

# 2. Criar e ativar ambiente virtual
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Instalar dependências
pip install -r requirements.txt

# 4. Configurar variáveis de ambiente
cp .env.example .env
# edite o .env e adicione sua GOOGLE_API_KEY (ou OPENAI_API_KEY)

# 5. Rodar a API localmente
uvicorn src.main:app --reload
```

### Testando a API

```bash
curl -X POST http://localhost:8000/perguntar \
  -H "Content-Type: application/json" \
  -d '{"pergunta": "Qual é a política de férias descrita no documento?"}'
```

## Exemplos de perguntas e respostas

> `[TODO: preencher com exemplos reais obtidos durante os testes do agente]`

| Pergunta | Resposta do agente |
|---|---|
| `[TODO]` | `[TODO]` |
| `[TODO]` | `[TODO]` |
| `[TODO]` | `[TODO]` |

## Deploy na OCI

`[TODO: detalhar passo a passo específico realizado]`

Resumo do processo:

1. Build da imagem Docker da aplicação.
2. Provisionamento de uma instância Compute **Always Free** (Ampere A1) na OCI.
3. Upload/build da imagem na instância (via OCIR ou diretamente na VM).
4. Configuração da Security List para liberar a porta da API (ex: 8000).
5. Execução do container na instância.
6. Validação do acesso público via IP/porta da instância.

**Link da aplicação em produção:** `[TODO: inserir link público]`

**Screenshot da aplicação funcionando:**

`[TODO: inserir imagem, ex: ![Aplicação rodando na OCI](docs/screenshot.png)]`

## Limitações e melhorias futuras

- O agente responde apenas com base no documento indexado (não busca informações externas).
- `[TODO: outras limitações identificadas durante os testes]`

Possíveis melhorias:

- Suporte a múltiplos documentos simultaneamente.
- Interface web simples para consulta (além da API).
- Cache de respostas para perguntas frequentes.
- Monitoramento de custo/uso da API do LLM.

## Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](./LICENSE) para mais detalhes.
