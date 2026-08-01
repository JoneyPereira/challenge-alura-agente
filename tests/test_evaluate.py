"""Runner de avaliação: classificação dos casos e critérios de aceite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import Settings
from src.evaluate import (
    CASOS_PADRAO,
    Resultado,
    avaliar_caso,
    carregar_casos,
    executar,
    normalizar,
    resumir,
)
from src.rag import RECUSA_PADRAO, RagService
from src.vectorstore import VectorIndex
from tests.conftest import FakeEmbedder, FakeGenerator


def _resposta(texto: str, trechos: list[str]) -> str:
    return json.dumps({"resposta": texto, "trechos_utilizados": trechos}, ensure_ascii=False)


def test_conjunto_de_avaliacao_cobre_as_categorias_exigidas():
    """Fase 1: 12 casos, com diretas, paráfrases, multi-trecho e fora de escopo."""
    casos = carregar_casos()

    por_categoria: dict[str, int] = {}
    for caso in casos:
        por_categoria[caso["categoria"]] = por_categoria.get(caso["categoria"], 0) + 1

    assert len(casos) >= 12
    assert por_categoria["direta"] >= 5
    assert por_categoria["parafrase"] >= 3
    assert por_categoria["multi-trecho"] >= 2
    assert por_categoria["fora-de-escopo"] >= 2
    assert len({caso["id"] for caso in casos}) == len(casos)

    for caso in casos:
        if caso["respondivel"]:
            assert caso["paginas_esperadas"], f"{caso['id']} sem página esperada"
            assert caso["palavras_chave"], f"{caso['id']} sem palavras-chave"
        else:
            assert caso["paginas_esperadas"] == []


def test_normalizar_remove_acentos_e_caixa():
    assert normalizar("Transação Automática") == "transacao automatica"


def test_caso_respondivel_aprovado_quando_pagina_e_termos_batem(
    indice: VectorIndex, settings: Settings
):
    alvo = indice.chunks[0]
    servico = RagService(
        indice,
        FakeEmbedder(),
        FakeGenerator(_resposta("São 1.000 transações; acima disso é rejeitado.", [alvo.chunk_id])),
        settings,
    )
    caso = {
        "id": "d01",
        "categoria": "direta",
        "pergunta": alvo.text,
        "respondivel": True,
        "paginas_esperadas": [4],
        "palavras_chave": [["1.000"], ["rejeit"]],
    }

    resultado = avaliar_caso(servico, caso)

    assert resultado.fonte_correta
    assert resultado.resposta_correta
    assert resultado.citou_fonte
    assert resultado.aprovado
    assert resultado.palavras_faltantes == []


def test_caso_reprova_quando_a_pagina_retornada_e_outra(indice: VectorIndex, settings: Settings):
    alvo = indice.chunks[0]
    servico = RagService(
        indice,
        FakeEmbedder(),
        FakeGenerator(_resposta("São 1.000 transações.", [alvo.chunk_id])),
        settings,
    )
    caso = {
        "id": "x",
        "categoria": "direta",
        "pergunta": alvo.text,
        "respondivel": True,
        "paginas_esperadas": [99],
        "palavras_chave": [["1.000"]],
    }

    resultado = avaliar_caso(servico, caso)

    assert resultado.fonte_correta is False
    assert resultado.aprovado is False


def test_caso_reprova_quando_faltam_termos_esperados(indice: VectorIndex, settings: Settings):
    alvo = indice.chunks[0]
    servico = RagService(
        indice,
        FakeEmbedder(),
        FakeGenerator(_resposta("Existe um limite por requisição.", [alvo.chunk_id])),
        settings,
    )
    caso = {
        "id": "x",
        "categoria": "direta",
        "pergunta": alvo.text,
        "respondivel": True,
        "paginas_esperadas": [4],
        "palavras_chave": [["1.000", "1000"]],
    }

    resultado = avaliar_caso(servico, caso)

    assert resultado.resposta_correta is False
    assert resultado.palavras_faltantes == ["1.000 | 1000"]


def test_caso_fora_de_escopo_aprova_apenas_com_recusa_sem_fontes(
    indice: VectorIndex, settings: Settings
):
    caso = {
        "id": "f01",
        "categoria": "fora-de-escopo",
        "pergunta": "Qual é a alíquota do IBS em 2027?",
        "respondivel": False,
        "paginas_esperadas": [],
        "palavras_chave": [],
    }

    recusou = avaliar_caso(
        RagService(indice, FakeEmbedder(), FakeGenerator(_resposta(RECUSA_PADRAO, [])), settings),
        caso,
    )
    respondeu = avaliar_caso(
        RagService(
            indice,
            FakeEmbedder(),
            FakeGenerator(_resposta("A alíquota é 26,5%.", [indice.chunks[0].chunk_id])),
            settings,
        ),
        caso,
    )

    assert recusou.aprovado
    assert recusou.recusou
    assert respondeu.aprovado is False


def test_resumir_aplica_os_limiares_do_planejamento():
    respondiveis = [
        Resultado(
            id=f"d{n}",
            categoria="direta",
            pergunta="?",
            respondivel=True,
            resposta="texto",
            chunks_citados=["c"],
            fonte_correta=True,
            resposta_correta=True,
            citou_fonte=True,
        )
        for n in range(10)
    ]
    fora = Resultado(
        id="f01",
        categoria="fora-de-escopo",
        pergunta="?",
        respondivel=False,
        resposta=RECUSA_PADRAO,
        recusou=True,
        citou_fonte=True,
    )

    aprovado = resumir([*respondiveis, fora])
    assert aprovado["aprovado"] is True
    assert aprovado["taxa_fonte_correta"] == 1.0

    respondiveis[0].fonte_correta = False
    respondiveis[1].fonte_correta = False
    reprovado = resumir([*respondiveis, fora])
    assert reprovado["criterios"]["fonte_correta_min_90"] is False
    assert reprovado["aprovado"] is False


def test_resumir_reprova_afirmacao_sem_citacao():
    sem_citacao = Resultado(
        id="d01",
        categoria="direta",
        pergunta="?",
        respondivel=True,
        resposta="Afirmação sem fonte.",
        fonte_correta=True,
        resposta_correta=True,
    )

    resumo = resumir([sem_citacao])

    assert resumo["criterios"]["citacao_em_todas_as_afirmacoes"] is False


def test_executar_gera_relatorio_e_resultados(
    indice: VectorIndex, settings: Settings, tmp_path: Path
):
    servico = RagService(
        indice, FakeEmbedder(), FakeGenerator(_resposta(RECUSA_PADRAO, [])), settings
    )
    relatorio = tmp_path / "evaluation.md"
    resultados = tmp_path / "evaluation-results.json"

    resumo = executar(
        settings,
        servico=servico,
        casos_path=CASOS_PADRAO,
        relatorio_path=relatorio,
        resultados_path=resultados,
    )

    assert relatorio.is_file()
    assert "# Relatório de avaliação" in relatorio.read_text(encoding="utf-8")
    dados = json.loads(resultados.read_text(encoding="utf-8"))
    assert len(dados["casos"]) == resumo["total"]
    assert dados["configuracao"]["retrieval_k"] == settings.retrieval_k
    # O gerador recusa tudo: as perguntas fora de escopo passam, as demais não.
    assert resumo["taxa_recusa_correta"] == 1.0
    assert resumo["aprovado"] is False


@pytest.mark.parametrize("campo", ["taxa_fonte_correta", "taxa_resposta_correta"])
def test_resumir_com_lista_vazia_nao_divide_por_zero(campo: str):
    assert resumir([])[campo] == 1.0
