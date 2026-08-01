"""Clientes do Gemini usados pela ingestão e pela consulta.

O restante do código depende apenas dos protocolos declarados aqui, o que permite
substituir os provedores por duplos de teste sem chamadas reais nem chave de API.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.config import Settings

DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"


class ProviderError(RuntimeError):
    """Falha ao chamar o provedor de IA."""


class ProviderTimeout(ProviderError):
    """O provedor não respondeu dentro do tempo configurado."""


@runtime_checkable
class Embedder(Protocol):
    """Gera embeddings para trechos e para perguntas."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class TextGenerator(Protocol):
    """Gera a resposta final a partir do prompt montado."""

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class GeminiEmbedder:
    """Embeddings do Gemini com o task_type adequado a cada lado da busca."""

    def __init__(self, settings: Settings, batch_size: int = 50) -> None:
        api_key = _require_api_key(settings)
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self._dimensions = settings.embedding_dimensions
        self._batch_size = batch_size
        self._client = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=api_key,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._client.embed_documents(
                texts,
                batch_size=self._batch_size,
                task_type=DOCUMENT_TASK_TYPE,
                output_dimensionality=self._dimensions,
            )
        except Exception as exc:  # pragma: no cover - exige chamada real
            raise ProviderError(f"Falha ao gerar embeddings dos trechos: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        try:
            return self._client.embed_query(
                text,
                task_type=QUERY_TASK_TYPE,
                output_dimensionality=self._dimensions,
            )
        except Exception as exc:  # pragma: no cover - exige chamada real
            raise ProviderError(f"Falha ao gerar o embedding da pergunta: {exc}") from exc


class GeminiTextGenerator:
    """Chamada ao modelo de chat com temperatura mínima e saída em JSON."""

    def __init__(self, settings: Settings) -> None:
        api_key = _require_api_key(settings)
        from langchain_google_genai import ChatGoogleGenerativeAI

        self._client = ChatGoogleGenerativeAI(
            model=settings.chat_model,
            google_api_key=api_key,
            temperature=0,
            timeout=settings.llm_timeout_seconds,
            max_retries=1,
            response_mime_type="application/json",
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            message = self._client.invoke([("system", system_prompt), ("human", user_prompt)])
        except Exception as exc:  # pragma: no cover - exige chamada real
            if _looks_like_timeout(exc):
                raise ProviderTimeout("O provedor de IA não respondeu a tempo.") from exc
            raise ProviderError(f"Falha ao consultar o provedor de IA: {exc}") from exc
        return _message_to_text(message)


def _require_api_key(settings: Settings) -> str:
    api_key = settings.google_api_key_value
    if not api_key:
        raise ProviderError("GOOGLE_API_KEY não configurada.")
    return api_key


def _looks_like_timeout(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    return "timeout" in f"{type(exc).__name__} {exc}".lower()


def _message_to_text(message: object) -> str:
    """Extrai texto de uma AIMessage, que pode conter blocos em vez de string."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        ]
        return "".join(parts)
    return str(content)
