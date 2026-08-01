# Relatório de avaliação

**Ainda não executado.** Este arquivo é gerado automaticamente e será sobrescrito
por:

```bash
python -m src.evaluate
```

O comando exige `GOOGLE_API_KEY` válida e o índice já gerado
(`python -m src.ingest`), porque avalia o RAG real — os testes automatizados usam
provedores simulados e não substituem esta etapa.

Ele produz, além deste relatório, `docs/evaluation-results.json` com os resultados
estruturados, e termina com código de saída 1 se algum critério ficar abaixo do
mínimo definido no planejamento:

| Critério | Mínimo |
|---|---:|
| Fonte correta nas perguntas respondíveis | 90% |
| Resposta correta nas perguntas respondíveis | 85% |
| Citação em respostas que afirmam informação do documento | 100% |
| Recusa correta nas perguntas fora do escopo | 100% |
| Casos sem falha de execução | 100% |

Os 12 casos avaliados estão em `tests/fixtures/evaluation.json`: 5 perguntas
diretas, 3 paráfrases, 2 que dependem de mais de um trecho e 2 deliberadamente
fora do escopo.

Qualquer ajuste de `CHUNK_SIZE`, `CHUNK_OVERLAP` ou `RETRIEVAL_K` feito a partir
deste relatório deve ser registrado no README junto com o resultado que o
motivou.
