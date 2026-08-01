"""Fixtures compartilhadas. Nenhum teste faz chamada real ao provedor de IA."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from src.config import Settings
from src.documents import Chunk
from src.vectorstore import Manifest, VectorIndex

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"

DIMENSOES = 16


def vetor_deterministico(texto: str, dimensoes: int = DIMENSOES) -> list[float]:
    """Embedding reproduzível derivado do hash do texto.

    Textos iguais produzem vetores iguais e textos parecidos não são, de
    propósito, parecidos: os testes verificam contratos, não qualidade semântica.
    """
    digest = hashlib.sha256(texto.strip().lower().encode("utf-8")).digest()
    bruto = np.frombuffer(digest[:dimensoes], dtype=np.uint8).astype("float32")
    vetor = bruto / 255.0
    return vetor.tolist()


class FakeEmbedder:
    """Embedder local que registra as chamadas recebidas."""

    def __init__(self, dimensoes: int = DIMENSOES) -> None:
        self.dimensoes = dimensoes
        self.documentos_embutidos: list[str] = []
        self.perguntas_embutidas: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documentos_embutidos.extend(texts)
        return [vetor_deterministico(text, self.dimensoes) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.perguntas_embutidas.append(text)
        return vetor_deterministico(text, self.dimensoes)


class FakeGenerator:
    """Gerador que devolve respostas pré-programadas em sequência."""

    def __init__(self, respostas: list[str] | str | None = None) -> None:
        if isinstance(respostas, str):
            respostas = [respostas]
        self.respostas = list(respostas or [])
        self.chamadas: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.chamadas.append((system_prompt, user_prompt))
        if not self.respostas:
            return json.dumps({"resposta": "Resposta padrão.", "trechos_utilizados": []})
        return self.respostas.pop(0) if len(self.respostas) > 1 else self.respostas[0]


@pytest.fixture
def documento_real() -> Path:
    caminho = PROJECT_ROOT / Settings().document_path
    if not caminho.is_file():
        pytest.skip(f"Documento de referência ausente: {caminho}")
    return caminho


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Configuração isolada, sem herdar .env nem variáveis do ambiente."""
    return Settings(
        _env_file=None,
        google_api_key="chave-gemini-de-teste",
        demo_api_key="chave-demo-de-teste",
        index_dir=tmp_path / "faiss",
        retrieval_k=3,
        question_max_length=200,
        rate_limit_requests=100,
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="manual-p004-c000",
            text="Cada informe poderá enviar, no máximo, 1.000 transações por requisição.",
            page=4,
            source="manual.pdf",
        ),
        Chunk(
            chunk_id="manual-p035-c000",
            text="A API responde erros com o media type application/problem+json (RFC 7807).",
            page=35,
            source="manual.pdf",
        ),
        Chunk(
            chunk_id="manual-p041-c000",
            text="Headers obrigatórios: messageId, correlationId, tenantId e timestamp.",
            page=41,
            source="manual.pdf",
        ),
    ]


@pytest.fixture
def indice(chunks: list[Chunk]) -> VectorIndex:
    vetores = np.asarray([vetor_deterministico(chunk.text) for chunk in chunks], dtype="float32")
    manifest = Manifest(
        document_name="manual.pdf",
        document_sha256="0" * 64,
        pages=43,
        chunk_count=len(chunks),
        chunk_size=1000,
        chunk_overlap=150,
        embedding_model="modelo-de-teste",
        embedding_dimensions=DIMENSOES,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return VectorIndex.build(chunks, vetores, manifest)
