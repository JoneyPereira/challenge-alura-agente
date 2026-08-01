"""Leitura do PDF e divisão em chunks com metadados de página."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

# O caractere U+00A0 e o espaco inquebravel comum na extracao de PDFs.
_WHITESPACE = re.compile("[ \t\xa0]+")
_BLANK_LINES = re.compile(r"\n{3,}")


class DocumentError(RuntimeError):
    """Falha ao ler ou extrair o documento de referência."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """Trecho indexável do documento."""

    chunk_id: str
    text: str
    page: int
    source: str

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "page": self.page,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Chunk:
        return cls(
            chunk_id=str(data["chunk_id"]),
            text=str(data["text"]),
            page=int(data["page"]),  # type: ignore[arg-type]
            source=str(data["source"]),
        )


@dataclass(frozen=True, slots=True)
class LoadedPage:
    """Página extraída do PDF, numerada a partir de 1."""

    page: int
    text: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    """Remove espaços redundantes preservando a estrutura de parágrafos."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def load_pages(pdf_path: Path) -> list[LoadedPage]:
    """Extrai o texto de cada página do PDF.

    Levanta DocumentError quando o arquivo não existe ou quando nenhuma página
    produz texto, o que indicaria um PDF digitalizado (fora do escopo do MVP).
    """
    if not pdf_path.is_file():
        raise DocumentError(f"Documento não encontrado: {pdf_path}")

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        pages = [
            LoadedPage(page=number, text=normalize_text(page.extract_text() or ""))
            for number, page in enumerate(reader.pages, start=1)
        ]
    except DocumentError:
        raise
    except Exception as exc:  # pragma: no cover - depende do arquivo de entrada
        raise DocumentError(f"Falha ao ler o PDF {pdf_path.name}: {exc}") from exc

    if not any(page.text for page in pages):
        raise DocumentError(
            f"Nenhum texto extraível em {pdf_path.name}. "
            "O MVP não suporta PDFs digitalizados nem OCR."
        )
    return pages


def split_pages(
    pages: list[LoadedPage],
    *,
    source: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Divide as páginas em chunks, descartando conteúdo vazio.

    O chunk_id carrega documento, página e posição para que a resposta possa ser
    conferida contra o trecho exato usado.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    stem = Path(source).stem[:40]

    chunks: list[Chunk] = []
    for page in pages:
        if not page.text.strip():
            continue
        for position, piece in enumerate(splitter.split_text(page.text)):
            text = piece.strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{stem}-p{page.page:03d}-c{position:03d}",
                    text=text,
                    page=page.page,
                    source=source,
                )
            )

    if not chunks:
        raise DocumentError("A divisão do documento não produziu nenhum trecho válido.")
    return chunks
