"""Avaliação reproduzível do RAG contra o conjunto de perguntas esperadas.

Executar com a chave configurada e o índice já gerado:

    python -m src.evaluate

Gera `docs/evaluation.md` e `docs/evaluation-results.json`. O comando termina com
código 1 quando algum critério de aceite do planejamento não é atingido.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from src.config import PROJECT_ROOT, Settings, get_settings
from src.providers import GeminiEmbedder, GeminiTextGenerator, ProviderError, RetryPolicy
from src.rag import RagService
from src.vectorstore import VectorIndex, VectorIndexError

logger = logging.getLogger("src.evaluate")

CASOS_PADRAO = PROJECT_ROOT / "tests" / "fixtures" / "evaluation.json"
RELATORIO_PADRAO = PROJECT_ROOT / "docs" / "evaluation.md"
RESULTADOS_PADRAO = PROJECT_ROOT / "docs" / "evaluation-results.json"

MIN_FONTE_CORRETA = 0.90
MIN_RESPOSTA_CORRETA = 0.85

# Espera entre casos. A avaliação dispara doze perguntas em sequência e o free
# tier do Gemini limita requisições por minuto; sem pausa a corrida termina em 429.
PAUSA_PADRAO = 6.0


def normalizar(texto: str) -> str:
    """Minúsculas e sem acentos, para comparar respostas de forma estável."""
    decomposto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(letra for letra in decomposto if not unicodedata.combining(letra))


@dataclass
class Resultado:
    """Resultado de um caso de avaliação."""

    id: str
    categoria: str
    pergunta: str
    respondivel: bool
    resposta: str = ""
    paginas_retornadas: list[int] = field(default_factory=list)
    paginas_esperadas: list[int] = field(default_factory=list)
    chunks_citados: list[str] = field(default_factory=list)
    latencia_ms: int = 0
    recusou: bool = False
    fonte_correta: bool = False
    resposta_correta: bool = False
    citou_fonte: bool = False
    palavras_faltantes: list[str] = field(default_factory=list)
    erro: str | None = None

    @property
    def aprovado(self) -> bool:
        if self.erro:
            return False
        if not self.respondivel:
            return self.recusou and not self.chunks_citados
        return self.fonte_correta and self.resposta_correta and self.citou_fonte


def carregar_casos(caminho: Path = CASOS_PADRAO) -> list[dict]:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    return dados["casos"]


def avaliar_caso(servico: RagService, caso: dict) -> Resultado:
    """Executa um caso e classifica o resultado sem julgamento subjetivo."""
    resultado = Resultado(
        id=caso["id"],
        categoria=caso["categoria"],
        pergunta=caso["pergunta"],
        respondivel=bool(caso["respondivel"]),
        paginas_esperadas=list(caso.get("paginas_esperadas", [])),
    )

    inicio = time.perf_counter()
    try:
        resposta = servico.answer(caso["pergunta"])
    except ProviderError as exc:
        resultado.erro = str(exc)
        resultado.latencia_ms = int((time.perf_counter() - inicio) * 1000)
        return resultado
    resultado.latencia_ms = int((time.perf_counter() - inicio) * 1000)

    resultado.resposta = resposta.resposta
    resultado.paginas_retornadas = [fonte.pagina for fonte in resposta.fontes]
    resultado.chunks_citados = [fonte.chunk_id for fonte in resposta.fontes]
    resultado.recusou = "nao encontrei essa informacao" in normalizar(resposta.resposta)
    resultado.citou_fonte = bool(resposta.fontes) or resultado.recusou

    if not resultado.respondivel:
        return resultado

    esperadas = set(resultado.paginas_esperadas)
    resultado.fonte_correta = bool(esperadas & set(resultado.paginas_retornadas))

    normalizada = normalizar(resposta.resposta)
    faltantes = [
        " | ".join(grupo)
        for grupo in caso.get("palavras_chave", [])
        if not any(normalizar(alternativa) in normalizada for alternativa in grupo)
    ]
    resultado.palavras_faltantes = faltantes
    resultado.resposta_correta = not faltantes and not resultado.recusou
    return resultado


def resumir(resultados: list[Resultado]) -> dict:
    """Consolida os critérios mínimos de aceite definidos no planejamento."""
    respondiveis = [item for item in resultados if item.respondivel]
    fora_escopo = [item for item in resultados if not item.respondivel]
    afirmativas = [
        item for item in resultados if not item.recusou and not item.erro and item.resposta
    ]

    def taxa(quantidade: int, total: int) -> float:
        return quantidade / total if total else 1.0

    fonte = taxa(sum(item.fonte_correta for item in respondiveis), len(respondiveis))
    correta = taxa(sum(item.resposta_correta for item in respondiveis), len(respondiveis))
    citacao = taxa(sum(bool(item.chunks_citados) for item in afirmativas), len(afirmativas))
    recusa = taxa(
        sum(item.recusou and not item.chunks_citados for item in fora_escopo), len(fora_escopo)
    )
    erros = [item.id for item in resultados if item.erro]
    latencias = sorted(item.latencia_ms for item in resultados if not item.erro)

    criterios = {
        "fonte_correta_min_90": fonte >= MIN_FONTE_CORRETA,
        "resposta_correta_min_85": correta >= MIN_RESPOSTA_CORRETA,
        "citacao_em_todas_as_afirmacoes": citacao >= 1.0,
        "recusa_correta_fora_de_escopo": recusa >= 1.0,
        "sem_falhas_de_execucao": not erros,
    }
    return {
        "total": len(resultados),
        "respondiveis": len(respondiveis),
        "fora_de_escopo": len(fora_escopo),
        "taxa_fonte_correta": round(fonte, 4),
        "taxa_resposta_correta": round(correta, 4),
        "taxa_citacao": round(citacao, 4),
        "taxa_recusa_correta": round(recusa, 4),
        "latencia_mediana_ms": latencias[len(latencias) // 2] if latencias else 0,
        "latencia_maxima_ms": latencias[-1] if latencias else 0,
        "casos_com_erro": erros,
        "criterios": criterios,
        "aprovado": all(criterios.values()),
    }


def renderizar_markdown(
    resultados: list[Resultado], resumo: dict, settings: Settings, manifest_info: dict
) -> str:
    """Monta o relatório legível de `docs/evaluation.md`."""
    gerado_em = datetime.now(UTC).isoformat(timespec="seconds")
    linhas = [
        "# Relatório de avaliação",
        "",
        f"Gerado em {gerado_em} por `python -m src.evaluate`.",
        "",
        "## Configuração avaliada",
        "",
        "| Parâmetro | Valor |",
        "|---|---|",
        f"| Documento | `{manifest_info.get('document_name', '-')}` |",
        f"| Trechos indexados | {manifest_info.get('chunk_count', '-')} |",
        f"| Modelo de resposta | `{settings.chat_model}` |",
        f"| Modelo de embeddings | `{settings.embedding_model}` |",
        f"| chunk_size | {settings.chunk_size} |",
        f"| chunk_overlap | {settings.chunk_overlap} |",
        f"| k | {settings.retrieval_k} |",
        "",
        "## Resumo",
        "",
        "| Critério | Resultado | Mínimo | Situação |",
        "|---|---:|---:|---|",
        _linha_criterio(
            "Fonte correta (respondíveis)", resumo["taxa_fonte_correta"], MIN_FONTE_CORRETA
        ),
        _linha_criterio(
            "Resposta correta (respondíveis)",
            resumo["taxa_resposta_correta"],
            MIN_RESPOSTA_CORRETA,
        ),
        _linha_criterio("Citação em afirmações", resumo["taxa_citacao"], 1.0),
        _linha_criterio("Recusa fora de escopo", resumo["taxa_recusa_correta"], 1.0),
        "",
        f"Latência mediana: {resumo['latencia_mediana_ms']} ms — "
        f"máxima: {resumo['latencia_maxima_ms']} ms.",
        "",
        f"**Resultado geral: {'aprovado' if resumo['aprovado'] else 'reprovado'}.**",
        "",
        "## Casos",
        "",
        "| ID | Categoria | Situação | Páginas esperadas | Páginas retornadas | Latência |",
        "|---|---|---|---|---|---:|",
    ]
    for item in resultados:
        linhas.append(
            f"| {item.id} | {item.categoria} | {'ok' if item.aprovado else 'falhou'} | "
            f"{_paginas(item.paginas_esperadas)} | {_paginas(item.paginas_retornadas)} | "
            f"{item.latencia_ms} ms |"
        )

    linhas += ["", "## Detalhamento", ""]
    for item in resultados:
        linhas += [
            f"### {item.id} — {item.categoria}",
            "",
            f"**Pergunta:** {item.pergunta}",
            "",
            f"**Resposta:** {item.erro or item.resposta}",
            "",
            f"**Fontes citadas:** {', '.join(item.chunks_citados) or 'nenhuma'}",
            "",
        ]
        if item.palavras_faltantes:
            linhas += [
                f"**Termos esperados ausentes:** {'; '.join(item.palavras_faltantes)}",
                "",
            ]
    return "\n".join(linhas) + "\n"


def _linha_criterio(nome: str, valor: float, minimo: float) -> str:
    situacao = "ok" if valor >= minimo else "abaixo do mínimo"
    return f"| {nome} | {valor:.0%} | {minimo:.0%} | {situacao} |"


def _paginas(paginas: list[int]) -> str:
    return ", ".join(str(pagina) for pagina in dict.fromkeys(paginas)) or "-"


def executar(
    settings: Settings,
    *,
    servico: RagService | None = None,
    casos_path: Path = CASOS_PADRAO,
    relatorio_path: Path = RELATORIO_PADRAO,
    resultados_path: Path = RESULTADOS_PADRAO,
    pausa: float = 0.0,
) -> dict:
    """Roda a avaliação completa e grava os artefatos."""
    if servico is None:
        politica = RetryPolicy.batch(settings)
        index = VectorIndex.load(settings.index_path)
        servico = RagService(
            index,
            GeminiEmbedder(settings, retry=politica),
            GeminiTextGenerator(settings, retry=politica),
            settings,
        )

    casos = carregar_casos(casos_path)
    resultados: list[Resultado] = []
    for posicao, caso in enumerate(casos):
        if posicao and pausa > 0:
            time.sleep(pausa)
        resultado = avaliar_caso(servico, caso)
        logger.info(
            "%s (%s): %s em %d ms",
            resultado.id,
            resultado.categoria,
            "ok" if resultado.aprovado else "falhou",
            resultado.latencia_ms,
        )
        resultados.append(resultado)

    resumo = resumir(resultados)
    manifest_info = servico.index.manifest.to_dict()

    relatorio_path.parent.mkdir(parents=True, exist_ok=True)
    relatorio_path.write_text(
        renderizar_markdown(resultados, resumo, settings, manifest_info), encoding="utf-8"
    )
    resultados_path.write_text(
        json.dumps(
            {
                "gerado_em": datetime.now(UTC).isoformat(timespec="seconds"),
                "configuracao": {
                    "chat_model": settings.chat_model,
                    "embedding_model": settings.embedding_model,
                    "chunk_size": settings.chunk_size,
                    "chunk_overlap": settings.chunk_overlap,
                    "retrieval_k": settings.retrieval_k,
                },
                "manifest": manifest_info,
                "resumo": resumo,
                "casos": [asdict(item) for item in resultados],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return resumo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Avalia o RAG contra o conjunto esperado.")
    parser.add_argument("--casos", type=Path, default=CASOS_PADRAO)
    parser.add_argument("--relatorio", type=Path, default=RELATORIO_PADRAO)
    parser.add_argument("--resultados", type=Path, default=RESULTADOS_PADRAO)
    parser.add_argument(
        "--pausa",
        type=float,
        default=PAUSA_PADRAO,
        help="segundos de espera entre casos, para não estourar a cota por minuto",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(levelname)s %(message)s")

    try:
        resumo = executar(
            settings,
            casos_path=args.casos,
            relatorio_path=args.relatorio,
            resultados_path=args.resultados,
            pausa=args.pausa,
        )
    except (VectorIndexError, ProviderError) as exc:
        logger.error("%s", exc)
        return 1

    for nome, atingido in resumo["criterios"].items():
        logger.info("%s: %s", nome, "ok" if atingido else "REPROVADO")
    logger.info("Relatório em %s", args.relatorio)
    return 0 if resumo["aprovado"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
