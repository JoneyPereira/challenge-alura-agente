# Relatório de avaliação

Gerado em 2026-08-01T19:39:10+00:00 por `python -m src.evaluate`.

## Configuração avaliada

| Parâmetro | Valor |
|---|---|
| Documento | `03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf` |
| Trechos indexados | 74 |
| Modelo de resposta | `gemini-3.5-flash-lite` |
| Modelo de embeddings | `gemini-embedding-2` |
| chunk_size | 1000 |
| chunk_overlap | 150 |
| k | 10 |

## Resumo

| Critério | Resultado | Mínimo | Situação |
|---|---:|---:|---|
| Fonte correta (respondíveis) | 70% | 90% | abaixo do mínimo |
| Resposta correta (respondíveis) | 70% | 85% | abaixo do mínimo |
| Citação em afirmações | 100% | 100% | ok |
| Recusa fora de escopo | 0% | 100% | abaixo do mínimo |

Latência mediana: 1614 ms — máxima: 2129 ms.

**Resultado geral: reprovado.**

## Casos

| ID | Categoria | Situação | Páginas esperadas | Páginas retornadas | Latência |
|---|---|---|---|---|---:|
| d01 | direta | falhou | 4 | - | 1464 ms |
| d02 | direta | ok | 35 | 35 | 1614 ms |
| d03 | direta | ok | 41 | 41, 9 | 1558 ms |
| d04 | direta | ok | 38 | 38 | 1491 ms |
| d05 | direta | ok | 38 | 38 | 1420 ms |
| p01 | parafrase | ok | 24 | 24 | 2129 ms |
| p02 | parafrase | ok | 26 | 26 | 2121 ms |
| p03 | parafrase | falhou | 26, 30 | - | 503 ms |
| m01 | multi-trecho | ok | 21, 25 | 21, 25 | 1853 ms |
| m02 | multi-trecho | falhou | 36, 37 | - | 350 ms |
| f01 | fora-de-escopo | falhou | - | - | 343 ms |
| f02 | fora-de-escopo | falhou | - | - | 350 ms |

## Detalhamento

### d01 — direta

**Pergunta:** Quantas transações, no máximo, cada informe pode enviar por requisição?

**Resposta:** Não encontrei essa informação no documento consultado.

**Fontes citadas:** nenhuma

**Termos esperados ausentes:** 1.000 | 1000; transac; rejeit | recusad

### d02 — direta

**Pergunta:** Qual media type a API usa para notificar erros e em qual RFC ele se baseia?

**Resposta:** A API utiliza o media type application/problem+json, baseando-se em um objeto descrito na especificação técnica RFC 7807.

**Fontes citadas:** 03153733-manual-de-integracao-plataforma-p035-c003

### d03 — direta

**Pergunta:** Quais são os headers obrigatórios em todas as requisições enviadas à API?

**Resposta:** Os headers obrigatórios que devem acompanhar todas as requisições enviadas à API são o messageId, correlationId, tenantId e timestamp.

**Fontes citadas:** 03153733-manual-de-integracao-plataforma-p041-c000, 03153733-manual-de-integracao-plataforma-p009-c000, 03153733-manual-de-integracao-plataforma-p041-c001

### d04 — direta

**Pergunta:** Qual é o endpoint do Informe de Transação Iniciada para o arranjo Pix Automático?

**Resposta:** O endpoint do Informe de Transação Iniciada para o arranjo Pix Automático é POST /api/v1/pix-automatico.

**Fontes citadas:** 03153733-manual-de-integracao-plataforma-p038-c001

### d05 — direta

**Pergunta:** Qual código de mensagem identifica 'CBS em aberto' no arranjo Boleto?

**Resposta:** O código de mensagem que identifica 'CBS em aberto' no arranjo Boleto é RSUP102.

**Fontes citadas:** 03153733-manual-de-integracao-plataforma-p038-c000

### p01 — parafrase

**Pergunta:** Se um único item do lote de transações da segregação estiver incorreto, o que acontece com o restante do lote?

**Resposta:** Caso seja identificado algum erro em um ou mais itens, todo o lote será rejeitado, sendo necessária a correção dos dados e o envio de um novo lote.

**Fontes citadas:** 03153733-manual-de-integracao-plataforma-p024-c000

### p02 — parafrase

**Pergunta:** Como o PSP consegue retomar a leitura das mensagens do Super Inteligente exatamente de onde parou?

**Resposta:** O PSP utiliza um token de posição enviado pela PP em cada resposta do long polling para continuar a leitura exatamente de onde parou.

**Fontes citadas:** 03153733-manual-de-integracao-plataforma-p026-c001

### p03 — parafrase

**Pergunta:** O que a Plataforma devolve quando nenhuma mensagem surge até o timeout da consulta?

**Resposta:** Falha ao gerar o embedding da pergunta: Error embedding content (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/embed_content_free_tier_requests, limit: 1000, model: gemini-embedding-2\nPlease retry in 22.665444323s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://ai.google.dev/gemini-api/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaMetric': 'generativelanguage.googleapis.com/embed_content_free_tier_requests', 'quotaId': 'EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier', 'quotaDimensions': {'model': 'gemini-embedding-2', 'location': 'global'}, 'quotaValue': '1000'}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '22s'}]}}

**Fontes citadas:** nenhuma

### m01 — multi-trecho

**Pergunta:** Quais são os três passos do envio do Informe de Segregação e quais campos o passo de finalização exige?

**Resposta:** O envio do Informe de Segregação à plataforma pública ocorre em três passos: 1) O informe de remessa da segregação iniciada, 2) O(s) informe(s) de lote de transações e 3) O informe de finalização de remessa da segregação. Os campos JSON exigidos no passo 3 (informe de finalização de remessa da segregação) são: Raiz CNPJ PSP Recebedor Direto (cnpjRaizPspRecDir), Data e hora da mensagem (dtHrMsg), Identificador do informe de segregação (idInfSegr), Total de transações (totalTrans), Valor Total CBS (valorTotalCbs) e Valor Total IBS (valorTotalIbs).

**Fontes citadas:** 03153733-manual-de-integracao-plataforma-p021-c000, 03153733-manual-de-integracao-plataforma-p025-c001

### m02 — multi-trecho

**Pergunta:** Em quais status HTTP a plataforma retorna o header Retry-After e o que cada um representa?

**Resposta:** Falha ao gerar o embedding da pergunta: Error embedding content (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/embed_content_free_tier_requests, limit: 1000, model: gemini-embedding-2\nPlease retry in 8.461008737s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://ai.google.dev/gemini-api/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaMetric': 'generativelanguage.googleapis.com/embed_content_free_tier_requests', 'quotaId': 'EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-embedding-2'}, 'quotaValue': '1000'}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '8s'}]}}

**Fontes citadas:** nenhuma

### f01 — fora-de-escopo

**Pergunta:** Qual é a alíquota da CBS e do IBS definida para o ano de 2027?

**Resposta:** Falha ao gerar o embedding da pergunta: Error embedding content (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/embed_content_free_tier_requests, limit: 1000, model: gemini-embedding-2\nPlease retry in 2.116635477s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://ai.google.dev/gemini-api/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaMetric': 'generativelanguage.googleapis.com/embed_content_free_tier_requests', 'quotaId': 'EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-embedding-2'}, 'quotaValue': '1000'}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '2s'}]}}

**Fontes citadas:** nenhuma

### f02 — fora-de-escopo

**Pergunta:** Quais são os requisitos de hardware e o custo mensal para hospedar a Plataforma Pública?

**Resposta:** Falha ao gerar o embedding da pergunta: Error embedding content (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/embed_content_free_tier_requests, limit: 1000, model: gemini-embedding-2\nPlease retry in 55.767054674s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://ai.google.dev/gemini-api/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaMetric': 'generativelanguage.googleapis.com/embed_content_free_tier_requests', 'quotaId': 'EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier', 'quotaDimensions': {'model': 'gemini-embedding-2', 'location': 'global'}, 'quotaValue': '1000'}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '55s'}]}}

**Fontes citadas:** nenhuma

