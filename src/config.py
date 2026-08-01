"""Configuração central da aplicação, validada a partir do ambiente."""

from __future__ import annotations

import functools
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DOCUMENT = "data/03153733-manual-de-integracao-plataforma-publica-de-split-payment-v1.pdf"


class Settings(BaseSettings):
    """Parâmetros de execução. Segredos vêm apenas do ambiente ou do arquivo .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Segredos. Ficam opcionais para que /health saiba relatar o que falta em vez de
    # impedir a aplicação de subir.
    google_api_key: SecretStr | None = None
    demo_api_key: SecretStr | None = None

    # Documento e índice
    document_path: Path = Path(DEFAULT_DOCUMENT)
    index_dir: Path = Path("storage/faiss")

    # Modelos. Confirme a disponibilidade com `python -m src.check_models`.
    chat_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int | None = Field(default=None, ge=64)

    # Parâmetros de RAG
    chunk_size: int = Field(default=1000, ge=200, le=8000)
    chunk_overlap: int = Field(default=150, ge=0)
    # k=10 veio da medição da Fase 5: com k=4 só 7 dos 10 casos respondíveis
    # tinham todas as páginas esperadas entre os trechos recuperados.
    retrieval_k: int = Field(default=10, ge=1, le=20)
    question_max_length: int = Field(default=1000, ge=10, le=4000)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)

    # Tentativas em falhas transitórias do provedor (cota, indisponibilidade).
    # A ingestão e a avaliação usam uma política mais paciente que a da API.
    provider_max_attempts: int = Field(default=3, ge=1, le=10)

    # Proteção do endpoint público
    rate_limit_requests: int = Field(default=30, ge=1)
    rate_limit_window_seconds: float = Field(default=60.0, gt=0)

    # Operação
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP deve ser menor que CHUNK_SIZE")
        return self

    def resolve(self, path: Path) -> Path:
        """Resolve caminhos relativos a partir da raiz do projeto."""
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def document_file(self) -> Path:
        return self.resolve(self.document_path)

    @property
    def index_path(self) -> Path:
        return self.resolve(self.index_dir)

    @property
    def google_api_key_value(self) -> str | None:
        return self.google_api_key.get_secret_value() if self.google_api_key else None

    @property
    def demo_api_key_value(self) -> str | None:
        return self.demo_api_key.get_secret_value() if self.demo_api_key else None


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Instância única de configuração. Use `get_settings.cache_clear()` nos testes."""
    return Settings()
