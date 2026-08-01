"""Índice vetorial FAISS persistido em disco, com manifesto e troca atômica.

A persistencia usa formatos explicitos (FAISS binário + JSON Lines) em vez de
pickle: o índice e carregado por um processo diferente do que o gerou e não deve
depender de desserialização de objetos arbitrários.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from src.documents import Chunk

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


class VectorIndexError(RuntimeError):
    """Falha ao carregar ou construir o índice vetorial."""


@dataclass(frozen=True, slots=True)
class Manifest:
    """Descreve como o índice foi gerado.

    Os campos usados por `signature` determinam quando a reindexação e necessária.
    """

    document_name: str
    document_sha256: str
    pages: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    embedding_dimensions: int
    created_at: str

    def signature(self) -> tuple[str, int, int, str, int]:
        return (
            self.document_sha256,
            self.chunk_size,
            self.chunk_overlap,
            self.embedding_model,
            self.embedding_dimensions,
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Manifest:
        known = {field: data[field] for field in cls.__slots__ if field in data}
        return cls(**known)  # type: ignore[arg-type]


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Normaliza para norma 1 de modo que o produto interno seja o cosseno."""
    matrix = np.asarray(vectors, dtype="float32")
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


@dataclass(slots=True)
class VectorIndex:
    """Índice em memória com os trechos correspondentes."""

    index: faiss.Index
    chunks: list[Chunk]
    manifest: Manifest

    @classmethod
    def build(cls, chunks: list[Chunk], vectors: np.ndarray, manifest: Manifest) -> VectorIndex:
        matrix = normalize(vectors)
        if matrix.shape[0] != len(chunks):
            raise VectorIndexError(
                f"{matrix.shape[0]} embeddings para {len(chunks)} trechos; "
                "a geração de embeddings ficou incompleta."
            )
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return cls(index=index, chunks=chunks, manifest=manifest)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Retorna os k trechos mais similares, do mais para o menos relevante."""
        if not self.chunks:
            return []
        scores, positions = self.index.search(normalize(query_vector), min(k, len(self.chunks)))
        results: list[tuple[Chunk, float]] = []
        for position, score in zip(positions[0], scores[0], strict=True):
            if position < 0:
                continue
            results.append((self.chunks[int(position)], float(score)))
        return results

    def save(self, directory: Path) -> None:
        """Grava o índice em um diretório temporário e o substitui atomicamente."""
        directory = Path(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=str(directory.parent)))
        try:
            faiss.write_index(self.index, str(staging / INDEX_FILE))
            with (staging / CHUNKS_FILE).open("w", encoding="utf-8") as handle:
                for chunk in self.chunks:
                    handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            (staging / MANIFEST_FILE).write_text(
                json.dumps(self.manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _replace_directory(staging, directory)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    @classmethod
    def load(cls, directory: Path) -> VectorIndex:
        directory = Path(directory)
        missing = [
            name
            for name in (INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE)
            if not (directory / name).is_file()
        ]
        if missing:
            raise VectorIndexError(
                f"Índice incompleto em {directory}: faltam {', '.join(missing)}. "
                "Execute `python -m src.ingest`."
            )

        try:
            index = faiss.read_index(str(directory / INDEX_FILE))
            with (directory / CHUNKS_FILE).open(encoding="utf-8") as handle:
                chunks = [Chunk.from_dict(json.loads(line)) for line in handle if line.strip()]
            manifest = Manifest.from_dict(
                json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
            )
        except VectorIndexError:
            raise
        except Exception as exc:
            raise VectorIndexError(f"Falha ao carregar o índice em {directory}: {exc}") from exc

        if index.ntotal != len(chunks):
            raise VectorIndexError(
                f"Índice com {index.ntotal} vetores e {len(chunks)} trechos; "
                "regenere com `python -m src.ingest --force`."
            )
        return cls(index=index, chunks=chunks, manifest=manifest)


def load_manifest(directory: Path) -> Manifest | None:
    """Lê apenas o manifesto, sem carregar o índice."""
    path = Path(directory) / MANIFEST_FILE
    if not path.is_file():
        return None
    try:
        return Manifest.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, TypeError, KeyError):
        return None


def _replace_directory(source: Path, target: Path) -> None:
    """Substitui `target` por `source` minimizando a janela de inconsistência.

    os.replace não substitui diretórios não vazios no Windows, então o diretório
    antigo e movido para o lado antes da troca e removido depois.
    """
    previous = target.with_name(f"{target.name}.previous")
    shutil.rmtree(previous, ignore_errors=True)
    if target.exists():
        os.replace(target, previous)
    try:
        os.replace(source, target)
    except OSError:
        if previous.exists() and not target.exists():
            os.replace(previous, target)
        raise
    finally:
        shutil.rmtree(previous, ignore_errors=True)
