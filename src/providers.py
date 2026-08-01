"""Clientes do Gemini usados pela ingestão e pela consulta.

O restante do código depende apenas dos protocolos declarados aqui, o que permite
substituir os provedores por duplos de teste sem chamadas reais nem chave de API.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from src.config import Settings

logger = logging.getLogger("src.providers")

DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"

# Marcadores de falha transitória. O free tier do Gemini responde 429 com
# RESOURCE_EXHAUSTED assim que a janela de requisições por minuto se esgota.
_RETRYABLE_MARKERS = (
    "429",
    "resource_exhausted",
    "resource exhausted",
    "rate limit",
    "ratelimit",
    "quota",
    "500",
    "503",
    "internal error",
    "unavailable",
    "overloaded",
)

# O servidor sugere quanto esperar: `retry_delay { seconds: 27 }` ou "retryDelay": "27s".
_RETRY_DELAY = re.compile(r"retry[_-]?delay\D{0,20}?(\d+(?:\.\d+)?)", re.IGNORECASE)

# Cota diária esgotada. O provedor ainda sugere uma espera de segundos, mas ela
# não resolve: insistir só queima tentativas até o limite virar no dia seguinte.
_DAILY_QUOTA = re.compile(r"per\s*day", re.IGNORECASE)


class ProviderError(RuntimeError):
    """Falha ao chamar o provedor de IA."""


class ProviderTimeout(ProviderError):
    """O provedor não respondeu dentro do tempo configurado."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Quantas vezes e por quanto tempo insistir depois de uma falha transitória.

    Duas situações diferentes: uma requisição HTTP em andamento não pode esperar
    meio minuto por causa de cota, mas a ingestão e a avaliação preferem esperar
    a insistir com o usuário para rodar tudo de novo.
    """

    max_attempts: int = 3
    base_delay: float = 2.0
    max_delay: float = 8.0
    honor_server_delay: bool = False

    @classmethod
    def interactive(cls, settings: Settings) -> RetryPolicy:
        """Política curta: protege a latência de `POST /perguntar`."""
        return cls(max_attempts=settings.provider_max_attempts, max_delay=4.0)

    @classmethod
    def batch(cls, settings: Settings) -> RetryPolicy:
        """Política paciente para ingestão e avaliação, que rodam fora do request."""
        return cls(
            max_attempts=max(6, settings.provider_max_attempts),
            base_delay=4.0,
            max_delay=64.0,
            honor_server_delay=True,
        )

    def delay_for(self, attempt: int, exc: Exception) -> float:
        """Espera do backoff exponencial, respeitando a sugestão do servidor."""
        espera = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
        if self.honor_server_delay:
            sugerida = _server_retry_delay(exc)
            if sugerida is not None:
                espera = max(espera, min(sugerida + 1.0, 120.0))
        return espera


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

    def __init__(
        self, settings: Settings, batch_size: int = 50, retry: RetryPolicy | None = None
    ) -> None:
        api_key = _require_api_key(settings)
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self._dimensions = settings.embedding_dimensions
        self._batch_size = batch_size
        self._retry = retry or RetryPolicy.interactive(settings)
        self._client = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=api_key,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        def chamada() -> list[list[float]]:
            return self._client.embed_documents(
                texts,
                batch_size=self._batch_size,
                task_type=DOCUMENT_TASK_TYPE,
                output_dimensionality=self._dimensions,
            )

        try:
            return _call_with_retry(chamada, self._retry, "embeddings dos trechos")
        except Exception as exc:  # pragma: no cover - exige chamada real
            raise ProviderError(f"Falha ao gerar embeddings dos trechos: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        def chamada() -> list[float]:
            return self._client.embed_query(
                text,
                task_type=QUERY_TASK_TYPE,
                output_dimensionality=self._dimensions,
            )

        try:
            return _call_with_retry(chamada, self._retry, "embedding da pergunta")
        except Exception as exc:  # pragma: no cover - exige chamada real
            raise ProviderError(f"Falha ao gerar o embedding da pergunta: {exc}") from exc


class GeminiTextGenerator:
    """Chamada ao modelo de chat com temperatura mínima e saída em JSON."""

    def __init__(self, settings: Settings, retry: RetryPolicy | None = None) -> None:
        api_key = _require_api_key(settings)
        from langchain_google_genai import ChatGoogleGenerativeAI

        self._retry = retry or RetryPolicy.interactive(settings)
        self._client = ChatGoogleGenerativeAI(
            model=settings.chat_model,
            google_api_key=api_key,
            temperature=0,
            timeout=settings.llm_timeout_seconds,
            max_retries=1,
            response_mime_type="application/json",
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        def chamada() -> object:
            return self._client.invoke([("system", system_prompt), ("human", user_prompt)])

        try:
            message = _call_with_retry(chamada, self._retry, "resposta do modelo")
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


def _is_daily_quota(exc: Exception) -> bool:
    """Distingue o limite diário do limite por minuto."""
    return bool(_DAILY_QUOTA.search(str(exc)))


def _is_retryable(exc: Exception) -> bool:
    """Falhas de cota por minuto e indisponibilidade momentânea valem nova tentativa."""
    if _looks_like_timeout(exc) or _is_daily_quota(exc):
        return False
    descricao = f"{type(exc).__name__} {exc}".lower()
    return any(marcador in descricao for marcador in _RETRYABLE_MARKERS)


def _server_retry_delay(exc: Exception) -> float | None:
    """Lê a espera sugerida pelo próprio provedor, quando ela vem no erro."""
    encontrado = _RETRY_DELAY.search(str(exc))
    if not encontrado:
        return None
    try:
        return float(encontrado.group(1))
    except ValueError:  # pragma: no cover - o regex já garante o formato
        return None


def _call_with_retry[T](operacao: Callable[[], T], policy: RetryPolicy, descricao: str) -> T:
    """Executa `operacao`, insistindo apenas em falhas transitórias.

    O erro final é sempre o da última tentativa, para não mascarar a causa real.
    """
    ultimo: Exception
    for tentativa in range(1, max(1, policy.max_attempts) + 1):
        try:
            return operacao()
        except Exception as exc:
            ultimo = exc
            if tentativa >= policy.max_attempts or not _is_retryable(exc):
                raise
            espera = policy.delay_for(tentativa, exc)
            logger.warning(
                "Falha transitória ao obter %s (tentativa %d de %d). Nova tentativa em %.1fs.",
                descricao,
                tentativa,
                policy.max_attempts,
                espera,
            )
            time.sleep(espera)
    raise ultimo  # pragma: no cover - o laço sempre retorna ou levanta antes


def _is_thought_block(block: dict) -> bool:
    """Identifica blocos de raciocínio, que não fazem parte da resposta.

    Modelos com raciocínio devolvem o conteúdo em blocos e o pensamento pode vir
    marcado como texto. Concatenar tudo quebra o JSON esperado da resposta.
    """
    if block.get("thought") or block.get("thinking"):
        return True
    return str(block.get("type", "")).lower() in {"thinking", "reasoning", "thought"}


def _message_to_text(message: object) -> str:
    """Extrai texto de uma AIMessage, que pode conter blocos em vez de string."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
            elif not _is_thought_block(block):
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)
