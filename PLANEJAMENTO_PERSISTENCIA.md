# Planejamento adicional — Persistência vetorial

> Revisado em 02/08/2026. A revisão anterior (31/07/2026) descrevia um estado do
> código que não existe: `LocalFaissStore`, `DocumentRepository`, `run_ingestion`,
> `documents.json` e um fluxo de upload por PDF. Nada disso foi implementado. Este
> documento foi corrigido para partir do código real e para levar em conta o pivô
> de deploy para o Streamlit Community Cloud.

## 1. Objetivo

Evoluir a persistência do Assistente RAG sem alterar o contrato funcional. O
sistema deve suportar vários documentos sem misturar contexto entre eles,
sobreviver à recriação do processo e permitir backup e reindexação controlados.

Este plano trata **apenas** de persistência de busca vetorial. O PDF original
continua em armazenamento de arquivos ou de objetos; o banco vetorial não deve ser
usado como substituto do arquivo original nem como banco transacional de status.

## 2. Situação atual

O índice vive em `src/vectorstore.py`, na classe `VectorIndex`:

```text
PDF → src/documents.py (load_pages + split_pages → list[Chunk])
    → src/providers.py (GeminiEmbedder.embed_documents)
    → storage/faiss/
         ├── index.faiss     # faiss.IndexFlatIP, vetores normalizados (cosseno)
         ├── chunks.jsonl    # chunk_id, text, page, source — um por linha
         └── manifest.json   # hash do PDF, páginas, modelo, dimensão, parâmetros
```

Características do que já existe:

- **Um único documento.** `DOCUMENT_PATH` aponta para um PDF e `INDEX_DIR` para um
  índice. Não há upload, `documento_id`, diretório por documento nem status de
  ingestão.
- **Persistência sem pickle.** FAISS binário + JSON Lines + manifesto, em vez do
  `save_local` do LangChain, que exigiria `allow_dangerous_deserialization=True`.
- **Troca atômica.** `VectorIndex.save` grava em diretório temporário e substitui o
  anterior por `os.replace`; uma falha de cota no meio da ingestão não deixa a
  aplicação sem índice.
- **Reindexação detectada por manifesto.** `Manifest.signature()` compara hash do
  documento, `chunk_size`, `chunk_overlap`, modelo e dimensão do embedding.
- **Índice versionado no repositório.** Desde o pivô para o Streamlit Cloud,
  `storage/faiss/` é commitado: o deploy sobe já indexado e o boot é leitura de
  arquivo, sem gastar cota de embeddings.
- **Um núcleo, dois pontos de entrada.** `src/service.py:build_rag_service` carrega
  o índice e os provedores; `app.py` (Streamlit) e `src/main.py` (API) consomem o
  mesmo `RagService`.

Limitações que motivam este plano:

- o índice não é um serviço compartilhado entre processos ou réplicas;
- os textos e metadados dos chunks ficam acoplados ao artefato do índice;
- não há filtro por documento — o isolamento hoje é "um índice, um documento";
- backup depende de copiar o diretório (ou, hoje, do próprio Git);
- busca híbrida e reindexação gradual ficam mais trabalhosas.

## 3. Quando esta migração se justifica

**Ela ainda não se justifica.** Para um único documento de 74 trechos, versionado
no repositório, o FAISS em disco é estritamente melhor: zero infraestrutura, zero
custo, zero latência de rede e nenhum serviço a manter no ar.

Os gatilhos que tornam este plano necessário:

| Gatilho | Por quê |
|---|---|
| Upload de PDFs pelo usuário (§13.1 de [PLANEJAMENTO.md](PLANEJAMENTO.md)) | Um índice por documento vira um diretório por documento; o filtro por `document_id` numa coleção única é mais simples de operar |
| Mais de uma réplica da aplicação | Índice em disco local não é compartilhado |
| Volume que não cabe em memória | `IndexFlatIP` carrega tudo; Qdrant tem `on_disk` e memmap |
| Necessidade de busca híbrida | Filtro por payload e busca esparsa combinada |
| Backup e restauração auditáveis | Snapshots de coleção em vez de cópia de diretório |

Enquanto nenhum desses gatilhos existir, adotar um banco vetorial adiciona um
serviço para manter no ar sem resolver um problema real.

## 4. Restrição de deploy que o pivô introduziu

O plano original recomendava **Qdrant self-hosted na mesma VM da OCI**, como
serviço do Compose. Isso pressupunha uma VM, que o projeto deixou de ter: o
Streamlit Community Cloud roda um único processo Python a partir do repositório e
**não permite executar um container adicional ao lado da aplicação**.

Há três caminhos, e a escolha depende de onde a aplicação estiver hospedada:

| Caminho | Onde o vetor mora | Implicação |
|---|---|---|
| **A. Manter FAISS** | `storage/faiss/`, versionado | Compatível com o deploy atual. Suficiente até um dos gatilhos da §3 aparecer |
| **B. Qdrant gerenciado** | Qdrant Cloud (free tier de 1 GB) | Compatível com o Streamlit Cloud: só precisa de URL + API key nos secrets. Adiciona latência de rede por consulta e uma dependência externa |
| **C. Qdrant self-hosted** | Container na mesma VM da API | Exige retomar o caminho OCI/Docker. Nesse cenário o Streamlit volta a ser cliente HTTP da API, como no plano de 31/07 |

**Recomendação:** permanecer em **A** até que um gatilho apareça; então avaliar
**B** se a aplicação continuar no Streamlit Cloud, e **C** se o deploy migrar para
uma VM. A abstração da §7.1 é o que permite adiar essa decisão sem retrabalho —
ela deve vir antes da escolha do banco, não depois.

## 5. Comparação objetiva

| Opção | Avaliação para este projeto | Decisão |
|---|---|---|
| **FAISS em disco** | Simples, sem custo e sem serviço a operar. Não resolve compartilhamento entre réplicas nem filtro por documento | **Manter enquanto o escopo for um documento** |
| **Qdrant** | Melhor equilíbrio entre busca vetorial, filtros por payload e persistência. Gerenciado no free tier, ou self-hosted numa VM | **Destino recomendado quando houver múltiplos documentos** |
| PostgreSQL + pgvector | Excelente se já houver PostgreSQL ou se a prioridade for manter metadados e vetores no mesmo banco transacional | Alternativa estratégica |
| Chroma persistente | Bom para protótipo local, mas adiciona menos valor que Qdrant para a evolução planejada | Não usar como destino de produção |

Se a decisão futura for **um único banco para documentos, status, permissões,
auditoria e vetores**, reavaliar para PostgreSQL + pgvector. Reduz a quantidade de
serviços, mas exige modelagem relacional, migrations e transações.

## 6. Arquitetura alvo

### Primeira etapa: banco vetorial sem alterar o domínio

```text
                       ┌──────────────────────┐
                       │ armazenamento do PDF │
                       │ arquivo ou Object St.│
                       └──────────┬───────────┘
                                  │
PDF → documents.py → Chunk[] → GeminiEmbedder
                                  │
                                  ▼
                       ┌──────────────────────┐
                       │  VectorStoreProtocol │
                       │  FAISS  ou  Qdrant   │
                       └──────────┬───────────┘
                                  │
pergunta → embed_query → filtro document_id → top-k → Gemini → fontes
```

`RagService` não muda de contrato: continua recebendo trechos com `chunk_id`,
`page`, `text` e `source`, montando o contexto e validando as citações.

### Segunda etapa: PostgreSQL opcional

Somente quando houver necessidade transacional: tabelas `documents` (substituindo
o status em arquivo), `document_ingestions` e `query_audits` — esta última sem
armazenar segredos nem o texto completo do documento. O PDF pode migrar para
Object Storage. O banco vetorial permanece responsável pela recuperação semântica.

## 7. Alterações previstas no código

### 7.1. Abstração do armazenamento — o primeiro passo, e o único urgente

Hoje `RagService.__init__` recebe um `VectorIndex` concreto (`src/rag.py`) e
`build_rag_service` o carrega diretamente (`src/service.py`). O projeto já usa
`Protocol` para os provedores de IA em `src/providers.py` — `Embedder` e
`TextGenerator` —, e é exatamente esse padrão que deve ser aplicado ao índice:

```python
@runtime_checkable
class VectorStore(Protocol):
    def search(self, query_vector, k: int, document_id: str | None = None
               ) -> list[tuple[Chunk, float]]: ...
    def upsert(self, chunks: list[Chunk], vectors, document_id: str) -> None: ...
    def delete_document(self, document_id: str) -> None: ...
    def count(self, document_id: str | None = None) -> int: ...
    def healthcheck(self) -> bool: ...
```

`VectorIndex` já implementa `search` com uma assinatura próxima — falta o
parâmetro de filtro, que na implementação FAISS pode ser ignorado enquanto houver
um documento só. `RagService` passa a depender do protocolo, e os testes ganham um
duplo em memória, como já ocorre com os provedores.

Manter a implementação FAISS durante toda a migração: ela é o caminho de rollback
e o duplo mais rápido para os testes.

### 7.2. Ingestão

`ingest()` em `src/ingest.py` hoje: lê o PDF, gera embeddings, monta `VectorIndex`
e chama `save()`. Com o protocolo, passa a:

1. extrair e dividir o PDF (sem mudança);
2. gerar embeddings em lotes (sem mudança);
3. validar dimensão, finitude e quantidade dos vetores (já existe);
4. criar a coleção se ela não existir;
5. publicar os pontos com upsert idempotente;
6. validar a quantidade publicada;
7. registrar no manifesto modelo, dimensão, versão do schema e contagem.

A checagem de idempotência por `Manifest.signature()` continua válida e evita
reindexar sem necessidade. Se qualquer etapa falhar, os pontos parcialmente
publicados devem ser removidos pelo `document_id`, sem afetar os demais documentos
— é o equivalente, no banco, da troca atômica que o FAISS faz hoje por diretório.

### 7.3. Consulta

Em `build_rag_service`:

- validar a conectividade e a existência da coleção, acumulando o problema na
  lista de `problemas` em vez de levantar exceção — é o comportamento atual e o
  que permite ao `/health` e à tela do Streamlit relatarem o que falta;
- verificar se a dimensão da coleção corresponde ao modelo configurado.

Em `RagService.retrieve`:

- gerar o embedding da pergunta (sem mudança);
- executar a busca com filtro de `document_id`;
- converter os payloads retornados em `Chunk`.

> Correção da revisão anterior: o texto dizia "converter os payloads em
> `langchain_core.documents.Document`". O projeto não usa `Document` no caminho de
> consulta — `src/rag.py` trabalha com a dataclass `Chunk` de `src/documents.py`, e
> é para ela que os payloads devem ser convertidos.

A validação de `chunk_id` contra os trechos realmente recuperados
(`RagService._resolve_sources`) permanece intacta: é ela que impede uma citação
inventada de virar fonte.

## 8. Configuração

No caminho **B** (Qdrant gerenciado), a configuração entra em `Settings`
(`src/config.py`) e chega por `.env` local ou `st.secrets` no Streamlit Cloud:

```dotenv
VECTOR_STORE=qdrant
QDRANT_URL=https://<cluster>.qdrant.io:6333
QDRANT_API_KEY=<segredo>
QDRANT_COLLECTION=rag_chunks_v1
VECTOR_CONNECT_TIMEOUT_SECONDS=5
VECTOR_QUERY_TIMEOUT_SECONDS=10
```

No caminho **C** (self-hosted), acrescentar o serviço ao `compose.yaml` sem expor
a porta publicamente:

```yaml
qdrant:
  image: ${QDRANT_IMAGE}          # versão fixada, nunca latest
  restart: unless-stopped
  volumes:
    - qdrant-storage:/qdrant/storage
  expose:
    - "6333"

volumes:
  qdrant-storage:
```

Nos dois casos: `VECTOR_STORE=faiss` continua sendo o padrão e o caminho de
rollback; o timeout do banco vetorial é separado do timeout do Gemini; e a
aplicação continua devolvendo 503 (API) ou a lista de problemas na tela
(Streamlit) quando o índice estiver indisponível.

## 9. Modelo de dados no Qdrant

### Coleção

Nome inicial: `rag_chunks_v1`.

- distância: `Cosine` — equivale ao `IndexFlatIP` com vetores normalizados de hoje;
- dimensão: descoberta no primeiro embedding e registrada no manifesto
  (`gemini-embedding-2` produziu 3072 na ingestão atual);
- uma coleção para todos os documentos, com índice de payload em `document_id`;
- nova coleção quando a dimensão ou o contrato do embedding for incompatível.

### Ponto vetorial

O payload espelha a dataclass `Chunk` mais os campos do `Manifest`:

```json
{
  "document_id": "uuid-do-documento-ou-default",
  "document_sha256": "c45ae4101fd140c76efb571810cc1eee67dcd525f7f15942401adfa065dda157",
  "chunk_id": "03153733-manual-de-integracao-plataforma-p021-c000",
  "source": "03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf",
  "page": 21,
  "text": "Texto integral do trecho",
  "embedding_model": "gemini-embedding-2",
  "ingestion_schema_version": 1,
  "chunk_size": 1000,
  "chunk_overlap": 150
}
```

Os nomes `chunk_id`, `text`, `page` e `source` são os de `Chunk.to_dict()`, para
que a conversão payload ↔ `Chunk` seja direta e o `chunks.jsonl` continue
utilizável como formato de exportação.

O ID do ponto deve ser derivado de `document_id`, `chunk_id`, modelo e versão da
ingestão — assim uma reexecução é idempotente e não duplica pontos. Antes de
publicar uma nova versão de um documento, remover ou substituir todos os pontos
daquele `document_id`, e só depois de a nova ingestão concluir.

Para o documento atual, usar o identificador lógico `default`:

```text
documento_id informado → filtro document_id = <uuid>
documento_id ausente   → filtro document_id = default
```

O filtro é obrigatório em qualquer consulta. Uma busca sem filtro recuperaria
trechos de outro PDF.

## 10. Backup, recuperação e segurança

### Backup

- snapshot periódico da coleção;
- cópia do snapshot para fora do ambiente de execução;
- backup dos PDFs originais;
- retenção definida por ambiente, com pelo menos uma cópia externa;
- teste periódico de **restauração**, não apenas de criação de backup.

Um volume persistente protege contra reinício do container, mas não contra perda
do ambiente, corrupção ou exclusão acidental. No caminho B, confirmar a política
de backup do provedor gerenciado antes de depender dela.

### Segurança

- no caminho C, Qdrant acessível apenas pela rede privada do Compose/VM;
- no caminho B, API key em `st.secrets` ou variável de ambiente, nunca no código;
- nunca registrar vetores, API keys ou texto completo de documentos em logs;
- aplicar autorização antes de aceitar o `document_id` usado no filtro — caso
  contrário o filtro vira um parâmetro de acesso controlado pelo cliente;
- sanitizar e limitar payloads e tamanho de lote;
- manter PDF e índice sujeitos à mesma política de retenção.

## 11. Fases de implementação

### Fase 0 — Contrato e baseline

- definir `VectorStoreProtocol` e adaptar `RagService` e `build_rag_service`;
- congelar o schema do payload e o identificador do documento padrão;
- medir a versão atual com `python -m src.evaluate` e registrar latência, top-k e
  taxa de fontes corretas.

> A última corrida da avaliação ficou incompleta por cota diária de embeddings
> (ver `docs/evaluation.md`). **O baseline precisa de uma corrida completa dos 12
> casos antes de servir como referência de comparação** — sem isso não há como
> distinguir uma regressão de recuperação de um artefato de cota.

**Saída:** contrato aprovado, FAISS ainda como única implementação, baseline
reproduzível.

### Fase 1 — Adapter do banco vetorial

- provisionar o Qdrant (cluster gerenciado no caminho B, serviço do Compose no C);
- criar coleção e índice de payload em `document_id`;
- implementar o adapter com upsert, busca filtrada, remoção e healthcheck;
- adicionar testes de integração opt-in, desativados por padrão no CI.

**Saída:** ingestão e consulta funcionando pelo adapter, com FAISS intacto.

### Fase 2 — Migração com rollback

- executar as duas implementações em dual-write durante uma janela controlada;
- comparar os top-k por pergunta do conjunto de avaliação;
- validar contagem, fontes e isolamento por documento;
- trocar a leitura via `VECTOR_STORE`;
- manter FAISS até concluir o período de rollback.

**Saída:** banco vetorial como caminho principal e rollback por variável de
ambiente.

### Fase 3 — Operação

- fixar a versão da imagem ou do cluster;
- restringir a rede e configurar o segredo;
- habilitar backup e retenção; definir RPO/RTO e o procedimento de restauração;
- observar latência, erros de timeout e uso de disco.

**Saída:** persistência operacional com evidência de restauração.

### Fase 4 — PostgreSQL, se necessário

Somente quando houver múltiplas réplicas, usuários, permissões, auditoria ou
consistência transacional nos metadados. Não adicionar PostgreSQL apenas para
substituir arquivos sem uma necessidade clara.

## 12. Critérios de aceite

- reiniciar a aplicação sem perder a capacidade de consultar documentos indexados;
- indexar dois PDFs e confirmar que cada pergunta consulta somente o seu
  `documento_id`;
- reprocessar o mesmo PDF sem duplicar pontos;
- interromper uma ingestão no meio e confirmar que ela não corrompe outro
  documento nem publica um índice parcial;
- rejeitar coleção com dimensão incompatível com o modelo configurado;
- restaurar a coleção a partir de um backup em ambiente limpo;
- preservar fontes, páginas, trechos e recusas do contrato atual;
- manter a avaliação dentro do baseline, com variação explicada quando houver
  mudança de recuperação;
- no caminho C, não deixar a porta do Qdrant exposta à internet.

## 13. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| **Migrar sem necessidade real** | Gatilhos explícitos na §3; FAISS permanece o padrão até que um deles ocorra |
| Streamlit Cloud não hospeda serviço adicional | Escolher entre banco gerenciado (B) ou retomar o caminho de VM (C); decidir só depois da abstração |
| Serviço vetorial externo vira ponto único de falha | Healthcheck no start, mensagem clara na interface e rollback por `VECTOR_STORE=faiss` |
| Latência de rede por consulta no caminho gerenciado | Medir contra o baseline antes de trocar a leitura; timeout separado do Gemini |
| Mudança do modelo altera a dimensão do vetor | Manifesto, coleção versionada e reindexação blue-green |
| Conteúdo duplicado após retry | IDs determinísticos, upsert idempotente e limpeza por documento |
| Falha depois de publicar parte dos chunks | Contagem de validação e rollback por `document_id` |
| Filtro ausente mistura documentos | O adapter exige `document_id` ou usa explicitamente `default` |
| Volume cresce sem controle | Cotas, retenção, métricas de disco e expiração de snapshots |
| Baseline incompleto mascara regressão | Corrida completa dos 12 casos antes da Fase 1 |
| Dependência adicional aumenta a operação | FAISS como fallback permanente; PostgreSQL só por necessidade |

## 14. Conclusão

O próximo incremento **não** é adotar Qdrant: é extrair `VectorStoreProtocol` e
fazer `RagService` depender dele, replicando o padrão que `src/providers.py` já
usa para os provedores de IA. Isso é barato, melhora os testes de imediato e adia
a escolha do banco — que passou a depender de onde a aplicação estará hospedada.

A adoção de um banco vetorial deve ser disparada por um dos gatilhos da §3,
tipicamente o upload de PDFs pelo usuário. A migração de status para PostgreSQL é
uma decisão posterior, condicionada à necessidade de dados transacionais e
múltiplas instâncias.

## 15. Referências técnicas

- [Qdrant — Storage](https://qdrant.tech/documentation/manage-data/storage/)
- [Qdrant — Filtering](https://qdrant.tech/documentation/search/filtering/)
- [Qdrant — Collections](https://qdrant.tech/documentation/manage-data/collections/)
- [Qdrant Cloud — free tier](https://qdrant.tech/documentation/cloud/)
- [pgvector — documentação oficial](https://github.com/pgvector/pgvector)
