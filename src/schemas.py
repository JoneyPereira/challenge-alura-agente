"""Contratos de entrada e saída da API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Fonte(BaseModel):
    """Trecho do documento que sustenta a resposta."""

    arquivo: str
    pagina: int
    trecho: str
    chunk_id: str


class PerguntaRequest(BaseModel):
    """Pergunta enviada a POST /perguntar.

    O limite máximo aceito pelo schema é proposital: `QUESTION_MAX_LENGTH` pode
    reduzi-lo em tempo de execução, mas nunca ampliá-lo.
    """

    pergunta: str = Field(min_length=3, max_length=4000)

    @field_validator("pergunta")
    @classmethod
    def _strip(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("A pergunta não pode ser vazia.")
        return stripped


class PerguntaResponse(BaseModel):
    """Resposta fundamentada e as fontes efetivamente utilizadas."""

    resposta: str
    fontes: list[Fonte] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Estado operacional, sem chamar o provedor de IA."""

    status: str
    indice_carregado: bool
    documento: str | None = None
    trechos_indexados: int | None = None
    detalhes: list[str] = Field(default_factory=list)


class ErroResponse(BaseModel):
    """Corpo padrão de erro. Nunca contém segredos nem stack trace."""

    detail: str
