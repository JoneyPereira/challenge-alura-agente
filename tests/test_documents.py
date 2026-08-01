"""Extração e divisão do documento de referência."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.documents import (
    DocumentError,
    LoadedPage,
    file_sha256,
    load_pages,
    normalize_text,
    split_pages,
)


def test_normalize_text_colapsa_espacos_e_linhas():
    # O caractere U+00A0 aparece com frequencia na extracao de PDFs.
    bruto = "Linha  um\u00a0com  espacos\n\n\n\nLinha dois  "
    assert normalize_text(bruto) == "Linha um com espacos\n\nLinha dois"


def test_load_pages_falha_quando_arquivo_nao_existe(tmp_path: Path):
    with pytest.raises(DocumentError, match="não encontrado"):
        load_pages(tmp_path / "inexistente.pdf")


def test_split_pages_gera_ids_com_pagina_e_posicao():
    paginas = [LoadedPage(page=7, text="A" * 250), LoadedPage(page=8, text="   ")]

    chunks = split_pages(paginas, source="manual.pdf", chunk_size=100, chunk_overlap=10)

    assert [chunk.page for chunk in chunks] == [7, 7, 7]
    assert chunks[0].chunk_id == "manual-p007-c000"
    assert chunks[2].chunk_id == "manual-p007-c002"
    assert all(chunk.source == "manual.pdf" for chunk in chunks)


def test_split_pages_descarta_paginas_vazias_e_falha_sem_conteudo():
    with pytest.raises(DocumentError, match="nenhum trecho"):
        split_pages(
            [LoadedPage(page=1, text="  \n \n ")],
            source="manual.pdf",
            chunk_size=100,
            chunk_overlap=10,
        )


def test_documento_real_e_textual_e_preserva_numeracao(documento_real: Path):
    """Fase 1: confirma que o PDF escolhido não exige OCR."""
    paginas = load_pages(documento_real)

    com_texto = [pagina for pagina in paginas if pagina.text]
    assert len(paginas) == 43
    assert len(com_texto) >= 35
    assert paginas[0].page == 1
    assert paginas[-1].page == len(paginas)

    # Trecho conhecido usado pelo conjunto de avaliação (caso d01).
    pagina_quatro = next(pagina for pagina in paginas if pagina.page == 4)
    assert "1.000 transações" in pagina_quatro.text


def test_split_do_documento_real_respeita_o_tamanho_configurado(documento_real: Path):
    paginas = load_pages(documento_real)

    chunks = split_pages(paginas, source=documento_real.name, chunk_size=1000, chunk_overlap=150)

    assert len(chunks) > 40
    assert all(chunk.text.strip() for chunk in chunks)
    assert max(len(chunk.text) for chunk in chunks) <= 1000
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_file_sha256_e_estavel(tmp_path: Path):
    arquivo = tmp_path / "dados.bin"
    arquivo.write_bytes(b"conteudo")
    assert file_sha256(arquivo) == file_sha256(arquivo)
    assert len(file_sha256(arquivo)) == 64
