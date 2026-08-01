"""Ingestão, persistência e recarga do índice."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.config import Settings
from src.documents import Chunk
from src.ingest import ingest
from src.vectorstore import (
    CHUNKS_FILE,
    INDEX_FILE,
    MANIFEST_FILE,
    Manifest,
    VectorIndex,
    VectorIndexError,
    load_manifest,
)
from tests.conftest import DIMENSOES, FakeEmbedder, vetor_deterministico


@pytest.fixture
def settings_pdf(settings: Settings, documento_real: Path) -> Settings:
    return settings.model_copy(update={"document_path": documento_real})


def test_ingest_persiste_indice_carregavel_em_outro_processo(settings_pdf: Settings):
    embedder = FakeEmbedder()

    indice = ingest(settings_pdf, embedder=embedder, force=True)

    assert indice is not None
    recarregado = VectorIndex.load(settings_pdf.index_path)
    assert recarregado.index.ntotal == indice.index.ntotal
    assert len(recarregado.chunks) == len(indice.chunks)
    assert recarregado.chunks[0].chunk_id == indice.chunks[0].chunk_id


def test_ingest_grava_manifesto_com_hash_modelo_e_parametros(settings_pdf: Settings):
    ingest(settings_pdf, embedder=FakeEmbedder(), force=True)

    manifest = load_manifest(settings_pdf.index_path)

    assert manifest is not None
    assert manifest.document_name == settings_pdf.document_file.name
    assert len(manifest.document_sha256) == 64
    assert manifest.pages == 43
    assert manifest.chunk_size == settings_pdf.chunk_size
    assert manifest.chunk_overlap == settings_pdf.chunk_overlap
    assert manifest.embedding_model == settings_pdf.embedding_model
    assert manifest.embedding_dimensions == DIMENSOES


def test_ingest_e_idempotente_e_reindexa_com_force(settings_pdf: Settings):
    primeiro = FakeEmbedder()
    ingest(settings_pdf, embedder=primeiro, force=True)

    segundo = FakeEmbedder()
    assert ingest(settings_pdf, embedder=segundo) is None
    assert segundo.documentos_embutidos == []

    terceiro = FakeEmbedder()
    assert ingest(settings_pdf, embedder=terceiro, force=True) is not None
    assert terceiro.documentos_embutidos


def test_ingest_reindexa_quando_o_chunking_muda(settings_pdf: Settings):
    ingest(settings_pdf, embedder=FakeEmbedder(), force=True)

    alterado = settings_pdf.model_copy(update={"chunk_size": 600, "chunk_overlap": 60})
    embedder = FakeEmbedder()
    assert ingest(alterado, embedder=embedder) is not None
    assert embedder.documentos_embutidos

    manifest = load_manifest(alterado.index_path)
    assert manifest is not None
    assert manifest.chunk_size == 600


def test_ingest_nao_destroi_indice_valido_quando_a_geracao_falha(settings_pdf: Settings):
    ingest(settings_pdf, embedder=FakeEmbedder(), force=True)
    manifesto_original = load_manifest(settings_pdf.index_path)

    class EmbedderQuebrado(FakeEmbedder):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("cota excedida")

    with pytest.raises(RuntimeError, match="cota excedida"):
        ingest(settings_pdf, embedder=EmbedderQuebrado(), force=True)

    assert load_manifest(settings_pdf.index_path) == manifesto_original
    VectorIndex.load(settings_pdf.index_path)


def test_indice_recusa_carregar_diretorio_incompleto(tmp_path: Path):
    destino = tmp_path / "faiss"
    destino.mkdir()
    (destino / MANIFEST_FILE).write_text("{}", encoding="utf-8")

    with pytest.raises(VectorIndexError, match="Índice incompleto"):
        VectorIndex.load(destino)


def test_indice_recusa_carregar_quando_trechos_e_vetores_divergem(
    tmp_path: Path, indice: VectorIndex
):
    destino = tmp_path / "faiss"
    indice.save(destino)

    with (destino / CHUNKS_FILE).open("a", encoding="utf-8") as handle:
        extra = Chunk(chunk_id="extra", text="sobra", page=99, source="manual.pdf")
        handle.write(json.dumps(extra.to_dict(), ensure_ascii=False) + "\n")

    with pytest.raises(VectorIndexError, match="regenere"):
        VectorIndex.load(destino)


def test_save_substitui_o_indice_anterior_sem_deixar_residuos(tmp_path: Path, indice: VectorIndex):
    destino = tmp_path / "faiss"
    indice.save(destino)
    indice.save(destino)

    assert sorted(item.name for item in destino.iterdir()) == sorted(
        [INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE]
    )
    assert [item.name for item in tmp_path.iterdir()] == ["faiss"]


def test_build_recusa_embeddings_incompletos(chunks: list[Chunk]):
    vetores = np.asarray([vetor_deterministico(chunks[0].text)], dtype="float32")
    manifest = Manifest(
        document_name="manual.pdf",
        document_sha256="0" * 64,
        pages=1,
        chunk_count=len(chunks),
        chunk_size=1000,
        chunk_overlap=150,
        embedding_model="modelo-de-teste",
        embedding_dimensions=DIMENSOES,
        created_at="2026-08-01T00:00:00+00:00",
    )

    with pytest.raises(VectorIndexError, match="incompleta"):
        VectorIndex.build(chunks, vetores, manifest)


def test_busca_retorna_o_trecho_correspondente(indice: VectorIndex, chunks: list[Chunk]):
    alvo = chunks[1]
    consulta = np.asarray(vetor_deterministico(alvo.text), dtype="float32")

    resultados = indice.search(consulta, k=2)

    assert resultados[0][0].chunk_id == alvo.chunk_id
    assert resultados[0][1] == pytest.approx(1.0, abs=1e-5)
    assert len(resultados) == 2
