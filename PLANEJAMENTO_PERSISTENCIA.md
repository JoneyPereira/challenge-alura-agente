# Planejamento adicional — Persistência vetorial

> Revisado em 31/07/2026.

## 1. Objetivo

Evoluir a persistência do Assistente RAG sem alterar o contrato funcional da API.
O sistema deve sobreviver à recriação do container, suportar vários documentos
no mesmo índice, evitar mistura de contexto entre documentos e permitir backup e
reindexação controlados.

Este plano trata de persistência de busca vetorial. O PDF original continua em
armazenamento de arquivos ou de objetos; o banco vetorial não deve ser usado
como substituto do arquivo original nem como banco transacional de status.

## 2. Situação atual

O projeto já persiste artefatos em volumes Docker, mas a busca é feita pelo
`LocalFaissStore`:

```text
PDF → chunks → embeddings → index.faiss + documents.json
                                  └── disco local/volume Docker
```

O upload de cada PDF possui um diretório próprio, com `source.pdf`,
`status.json` e um índice FAISS isolado. Isso funciona para uma única instância,
mas cria algumas limitações:

- o índice não é um serviço compartilhado entre processos ou réplicas;
- metadados e textos dos chunks ficam acoplados ao artefato FAISS;
- filtros por `documento_id`, versão ou modelo exigem carregar o índice correto;
- backup e observabilidade dependem da cópia dos volumes;
- uma evolução para busca híbrida ou reindexação gradual fica mais trabalhosa.

## 3. Decisão recomendada

### Qdrant self-hosted como banco vetorial

Para este projeto, a recomendação é o **Qdrant**, executado como serviço Docker
na mesma VM da OCI inicialmente.

Motivos:

1. É um mecanismo dedicado à busca vetorial, portanto a responsabilidade fica
   clara e a migração do FAISS pode ser encapsulada atrás de uma nova
   implementação de `VectorStore`.
2. O payload permite armazenar o texto e os metadados do chunk e filtrar a busca
   por `document_id`, modelo, versão da ingestão e outros campos.
3. O armazenamento em disco/memmap e o volume persistente atendem à necessidade
   de reiniciar o container sem perder os vetores.
4. Uma única coleção para todos os documentos evita criar e gerenciar uma
   coleção por upload; o filtro por documento mantém o isolamento lógico.
5. A solução deixa espaço para busca híbrida, índices de payload e evolução para
   maior volume sem reescrever a API.

Essa é uma decisão para o vetor, não para toda a persistência da aplicação. Na
primeira etapa, `DocumentRepository` pode continuar armazenando `status.json` e
os PDFs no volume existente. Se o sistema passar a ter usuários, permissões,
auditoria ou múltiplas réplicas, deve-se adicionar PostgreSQL para os dados
relacionais.

## 4. Comparação objetiva

| Opção | Avaliação para este projeto | Decisão |
|---|---|---|
| **Qdrant** | Melhor equilíbrio entre busca vetorial, filtros por payload, persistência em disco e execução na OCI | **Recomendada** |
| PostgreSQL + pgvector | Excelente se já houver PostgreSQL ou se a prioridade for manter metadados e vetores no mesmo banco transacional | Alternativa estratégica |
| Chroma persistente | Bom para protótipo local e desenvolvimento, mas adiciona menos valor que Qdrant para a evolução operacional planejada | Não usar como destino de produção |
| FAISS em volume | Continua simples e barato para uma instância, mas não resolve a separação entre índice, metadados e serviço compartilhado | Manter apenas como fallback/legado |

Se a decisão futura for adotar **um único banco para documentos, status,
permissões, auditoria e vetores**, a escolha deve ser reavaliada para
PostgreSQL + pgvector. Essa alternativa reduz a quantidade de serviços, mas
exige modelagem relacional, migrations, transações e uma camada de consulta SQL.

## 5. Arquitetura alvo

### Primeira etapa: Qdrant sem alterar o domínio da API

```text
                       ┌─────────────────────┐
                       │  DocumentRepository  │
                       │ status.json + PDF    │
                       └──────────┬──────────┘
                                  │
PDF → extração → chunks → Gemini Embeddings
                                  │
                                  ▼
                       ┌─────────────────────┐
                       │       Qdrant        │
                       │ vetores + payload   │
                       └──────────┬──────────┘
                                  │
Pergunta → embedding → filtro document_id → top-k → Gemini → fontes
```

O `api` e o worker de ingestão acessam Qdrant pela rede interna do Compose. A
porta 6333 não deve ser publicada na internet. O volume do Qdrant deve ser
persistente e incluído no plano de backup.

### Segunda etapa: PostgreSQL opcional

Quando houver necessidade de persistência transacional, migrar:

- `status.json` para a tabela `documents`;
- controle de ingestões para `document_ingestions`;
- auditoria de perguntas e respostas para `query_audits`, sem armazenar segredos;
- usuários, permissões e escopos documentais para tabelas próprias.

O PDF pode continuar em volume ou migrar para OCI Object Storage. O Qdrant
permanece responsável pela recuperação semântica.

## 6. Modelo de dados no Qdrant

### Coleção

Nome inicial: `rag_chunks_v1`.

- distância: `Cosine`;
- dimensão: descoberta a partir do primeiro embedding e registrada no manifesto;
- armazenamento: volume persistente, com `on_disk` avaliado conforme o volume e
  a memória da VM;
- uma coleção para todos os documentos;
- índice de payload para `document_id` e, se necessário, `tenant_id`;
- nova coleção quando a dimensão ou o contrato do embedding for incompatível.

### Ponto vetorial

Cada chunk será um ponto com ID determinístico e terá o seguinte payload:

```json
{
  "document_id": "uuid-do-documento-ou-default",
  "document_sha256": "sha256-do-pdf",
  "chunk_id": "hash-p004-c000",
  "source": "manual.pdf",
  "page": 4,
  "content": "Texto integral do chunk",
  "content_sha256": "sha256-do-texto",
  "embedding_model": "gemini-embedding-2",
  "ingestion_schema_version": 2,
  "chunk_size": 1000,
  "chunk_overlap": 150
}
```

O ID deve ser derivado de `document_id`, `chunk_id`, modelo e versão da
ingestão. Assim, uma reexecução é idempotente e não cria pontos duplicados.
Antes de publicar uma nova versão de um documento, remover ou substituir todos
os pontos filtrados por aquele `document_id`; a troca deve ocorrer somente após
a nova ingestão terminar com sucesso.

Para o documento padrão atual, usar um identificador lógico estável, como
`default`, e aplicar o filtro correspondente quando a requisição não informar
`documento_id`. Para uploads, o filtro deve ser obrigatório:

```text
documento_id informado → filtro document_id = UUID solicitado
documento_id ausente    → filtro document_id = default
```

Isso evita que uma pergunta feita para um PDF recupere chunks de outro PDF.

## 7. Alterações previstas no código

### 7.1. Abstração do armazenamento

Criar uma interface pequena, por exemplo `VectorStoreProtocol`, com operações
necessárias ao domínio:

- `from_documents` ou `upsert_documents`;
- `similarity_search(query, k, document_id)`;
- `delete_document(document_id)`;
- `healthcheck()`;
- `count(document_id)`.

Adaptar `RAGService` para depender dessa interface, e não de
`LocalFaissStore`. Manter `LocalFaissStore` durante a migração para permitir
rollback e testes unitários rápidos.

### 7.2. Ingestão

Alterar `run_ingestion` para:

1. extrair e dividir o PDF como hoje;
2. gerar embeddings em lotes;
3. validar dimensão, finitude e quantidade dos vetores;
4. criar a coleção se ela ainda não existir;
5. publicar os pontos com upsert idempotente;
6. validar a quantidade publicada;
7. atualizar o status para `ready` somente depois da confirmação;
8. registrar no manifesto o modelo, dimensão, versão do schema e contagem.

Se qualquer etapa falhar, o documento deve permanecer em `error` e os pontos
parcialmente publicados devem ser removidos pelo `document_id`, sem afetar os
demais documentos.

### 7.3. Consulta

No carregamento da aplicação:

- validar a conectividade com Qdrant no `/health`;
- verificar se a coleção existe e se sua dimensão corresponde ao modelo;
- gerar o embedding da pergunta;
- executar busca vetorial com filtro de `document_id`;
- converter os payloads retornados em `langchain_core.documents.Document`;
- preservar a validação atual de `chunk_id` e das fontes antes de responder.

O texto do payload é apenas o contexto recuperado. O arquivo original continua
sendo a fonte de retenção e eventual reprocessamento.

## 8. Compose e configuração

Adicionar um serviço Qdrant ao `compose.yaml`, sem expor a porta publicamente:

```yaml
qdrant:
  image: ${QDRANT_IMAGE}
  restart: unless-stopped
  volumes:
    - qdrant-storage:/qdrant/storage
  expose:
    - "6333"

volumes:
  qdrant-storage:
```

O valor de `QDRANT_IMAGE` deve ser fixado em uma versão validada, e não em
`latest`. A API e o worker devem receber configurações equivalentes a:

```dotenv
VECTOR_STORE=qdrant
QDRANT_URL=http://qdrant:6333
QDRANT_COLLECTION=rag_chunks_v1
QDRANT_API_KEY=<segredo-se-habilitado>
VECTOR_CONNECT_TIMEOUT_SECONDS=5
VECTOR_QUERY_TIMEOUT_SECONDS=10
```

O serviço deve ter health check e a API deve continuar retornando `503` quando o
índice vetorial estiver indisponível. O timeout do Qdrant deve ser separado do
timeout do Gemini.

## 9. Backup, recuperação e segurança

### Backup mínimo

- snapshot periódico da coleção Qdrant;
- cópia do volume ou snapshot para OCI Object Storage;
- backup dos PDFs originais;
- retenção definida por ambiente, com pelo menos uma cópia fora da VM;
- teste trimestral de restauração, não apenas criação de backup.

O volume persistente protege contra reinício do container, mas não contra perda
da VM, corrupção ou exclusão acidental.

### Segurança

- Qdrant acessível somente pela rede privada do Compose/VM;
- API key do Qdrant em secret ou variável protegida;
- nunca registrar vetores, API keys ou texto completo de documentos em logs;
- aplicar autorização antes de aceitar o `document_id` usado no filtro;
- sanitizar e limitar payloads e tamanho de lote;
- separar coleção/tenant ou aplicar filtro obrigatório quando houver dados de
  clientes diferentes;
- manter o PDF e o índice sujeitos à mesma política de retenção.

## 10. Fases de implementação

### Fase 0 — Contratos e benchmark

- definir a interface de `VectorStore`;
- congelar o schema do payload e o identificador lógico do documento padrão;
- medir a versão atual com o conjunto de avaliação;
- registrar latência, memória, top-k e taxa de fontes corretas.

**Saída:** contrato aprovado e baseline reproduzível.

### Fase 1 — Serviço Qdrant local

- adicionar Qdrant ao Compose;
- criar volume persistente, health check e configuração;
- criar coleção e índices de payload;
- implementar adapter com upsert, busca filtrada, remoção e healthcheck;
- adicionar testes de integração opt-in.

**Saída:** ingestão e consulta funcionando sem FAISS.

### Fase 2 — Migração sem indisponibilidade prolongada

- executar FAISS e Qdrant em modo dual-write durante uma janela controlada;
- comparar os top-k por pergunta;
- validar contagem, fontes e isolamento por documento;
- trocar a leitura para Qdrant;
- manter FAISS somente até concluir o rollback.

**Saída:** Qdrant como caminho principal e rollback documentado.

### Fase 3 — Produção na OCI

- fixar a imagem do Qdrant;
- restringir a rede e configurar secret;
- habilitar backup e retenção;
- definir RPO/RTO e procedimento de restauração;
- observar CPU, RAM, disco, latência e erros de timeout.

**Saída:** persistência operacional com evidência de restauração.

### Fase 4 — PostgreSQL, se necessário

Executar somente quando houver necessidade de múltiplas réplicas, usuários,
permissões, auditoria ou consistência transacional nos metadados. Não adicionar
PostgreSQL apenas para substituir os arquivos do MVP sem uma necessidade clara.

## 11. Critérios de aceite

- reiniciar `api` e `qdrant` sem perder a capacidade de consultar documentos já
  indexados;
- publicar dois PDFs e confirmar que cada pergunta consulta somente o seu
  `documento_id`;
- reprocessar o mesmo PDF sem duplicar pontos;
- falhar uma ingestão no meio e confirmar que ela não deixa o documento como
  `ready` nem corrompe outro documento;
- rejeitar coleção/modelo com dimensão incompatível;
- recuperar a coleção a partir de um backup em um ambiente limpo;
- preservar as fontes, páginas, trechos e recusas do contrato atual;
- manter a avaliação do RAG dentro do baseline, com variação explicada quando
  houver mudança de recuperação;
- não deixar a porta do Qdrant exposta à internet.

## 12. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Qdrant e API na mesma VM formam um ponto único de falha | Backup fora da VM e procedimento de restauração; HA fica fora desta fase |
| Mudança do modelo altera a dimensão do vetor | Manifesto, coleção versionada e reindexação blue-green |
| Conteúdo duplicado após retry | IDs determinísticos, upsert idempotente e filtro de limpeza por documento |
| Falha depois de publicar parte dos chunks | Estado `processing`, contagem de validação e rollback por `document_id` |
| Filtro ausente mistura documentos | Adapter exige `document_id` ou usa explicitamente `default` |
| Volume cresce sem controle | Cotas, retenção, métricas de disco e snapshots com política de expiração |
| Dependência adicional aumenta a operação | Manter FAISS como fallback temporário e adicionar PostgreSQL somente por necessidade |

## 13. Conclusão

Implementar Qdrant como banco vetorial persistente é uma evolução adequada para
o estado atual do projeto. O próximo incremento deve ser a abstração do
`VectorStore`, seguida do adapter Qdrant e dos testes de isolamento e
idempotência. A migração de status para PostgreSQL é uma decisão posterior,
condicionada à necessidade de dados transacionais e múltiplas instâncias.

### Referências técnicas

- [Qdrant — Storage](https://qdrant.tech/documentation/manage-data/storage/)
- [Qdrant — Filtering](https://qdrant.tech/documentation/search/filtering/)
- [Qdrant — Collections](https://qdrant.tech/documentation/manage-data/collections/)
- [pgvector — documentação oficial](https://github.com/pgvector/pgvector)
- [Chroma — PersistentClient](https://docs.trychroma.com/reference/python/client)
