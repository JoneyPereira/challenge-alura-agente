"""Ingestão offline: PDF -> trechos -> embeddings -> índice FAISS persistido.

Executar com:

    python -m src.ingest [--force]
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime

import numpy as np

from src.config import Settings, get_settings
from src.documents import Chunk, DocumentError, file_sha256, load_pages, split_pages
from src.providers import Embedder, GeminiEmbedder, ProviderError, RetryPolicy
from src.vectorstore import Manifest, VectorIndex, VectorIndexError, load_manifest

logger = logging.getLogger("src.ingest")


def build_chunks(settings: Settings) -> tuple[list[Chunk], int, str]:
    """Lê o PDF configurado e devolve os trechos, o total de páginas e o hash."""
    document = settings.document_file
    pages = load_pages(document)
    chunks = split_pages(
        pages,
        source=document.name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return chunks, len(pages), file_sha256(document)


def ingest(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    force: bool = False,
) -> VectorIndex | None:
    """Gera e persiste o índice.

    Retorna None quando o índice existente ja corresponde ao documento e aos
    parâmetros atuais e `force` não foi solicitado.
    """
    settings = settings or get_settings()
    chunks, pages, document_sha = build_chunks(settings)
    logger.info(
        "Documento %s: %d páginas, %d trechos", settings.document_file.name, pages, len(chunks)
    )

    existing = load_manifest(settings.index_path)
    if existing is not None and not force:
        # A dimensão só é conhecida depois de gerar os embeddings; sem valor fixado
        # em EMBEDDING_DIMENSIONS, a do índice existente é aceita como válida.
        current = (
            document_sha,
            settings.chunk_size,
            settings.chunk_overlap,
            settings.embedding_model,
            settings.embedding_dimensions or existing.embedding_dimensions,
        )
        if existing.signature() == current:
            try:
                VectorIndex.load(settings.index_path)
            except VectorIndexError as exc:
                logger.warning("Índice existente inválido (%s). Reindexando.", exc)
            else:
                logger.info(
                    "Índice atual ja corresponde ao documento e aos parâmetros. "
                    "Use --force para recriar."
                )
                return None

    embedder = embedder or GeminiEmbedder(settings, retry=RetryPolicy.batch(settings))
    logger.info("Gerando embeddings com %s...", settings.embedding_model)
    raw_vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    vectors = np.asarray(raw_vectors, dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ProviderError(
            f"O provedor devolveu {getattr(vectors, 'shape', '?')} embeddings "
            f"para {len(chunks)} trechos."
        )

    manifest = Manifest(
        document_name=settings.document_file.name,
        document_sha256=document_sha,
        pages=pages,
        chunk_count=len(chunks),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        embedding_model=settings.embedding_model,
        embedding_dimensions=int(vectors.shape[1]),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    index = VectorIndex.build(chunks, vectors, manifest)
    index.save(settings.index_path)
    logger.info(
        "Índice gravado em %s (%d vetores de %d dimensões)",
        settings.index_path,
        index.index.ntotal,
        manifest.embedding_dimensions,
    )
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Indexa o documento de referência.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="recria o índice mesmo que o documento e os parâmetros não tenham mudado",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    try:
        ingest(settings, force=args.force)
    except (DocumentError, ProviderError, VectorIndexError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
