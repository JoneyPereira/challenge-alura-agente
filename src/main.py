"""API FastAPI de consulta ao documento de referência."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from src import __version__
from src.config import Settings, get_settings
from src.providers import (
    Embedder,
    GeminiEmbedder,
    GeminiTextGenerator,
    ProviderError,
    ProviderTimeout,
    TextGenerator,
)
from src.rag import RagService
from src.schemas import ErroResponse, HealthResponse, PerguntaRequest, PerguntaResponse
from src.vectorstore import VectorIndex, VectorIndexError

logger = logging.getLogger("src.api")


@dataclass
class AppState:
    """Recursos carregados uma única vez na inicialização."""

    settings: Settings
    rag: RagService | None = None
    index: VectorIndex | None = None
    problemas: list[str] = field(default_factory=list)

    @property
    def pronto(self) -> bool:
        return self.rag is not None and not self.problemas


class RateLimiter:
    """Janela deslizante em memória, por IP de origem.

    Suficiente para uma instância de demonstração. Um deploy com múltiplas
    réplicas precisaria de um contador compartilhado.
    """

    def __init__(self, limite: int, janela_segundos: float) -> None:
        self._limite = limite
        self._janela = janela_segundos
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, chave: str) -> bool:
        agora = time.monotonic()
        async with self._lock:
            registros = self._hits[chave]
            while registros and agora - registros[0] > self._janela:
                registros.popleft()
            if len(registros) >= self._limite:
                return False
            registros.append(agora)
            if len(self._hits) > 10_000:  # limite defensivo de memória
                self._prune(agora)
            return True

    def _prune(self, agora: float) -> None:
        vazios = [
            chave
            for chave, registros in self._hits.items()
            if not registros or agora - registros[-1] > self._janela
        ]
        for chave in vazios:
            del self._hits[chave]


def build_rag_service(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    generator: TextGenerator | None = None,
) -> tuple[RagService | None, VectorIndex | None, list[str]]:
    """Carrega índice e provedores, acumulando o que impede a API de responder."""
    problemas: list[str] = []

    index: VectorIndex | None = None
    try:
        index = VectorIndex.load(settings.index_path)
    except VectorIndexError as exc:
        problemas.append(str(exc))

    if embedder is None or generator is None:
        if not settings.google_api_key_value:
            problemas.append("GOOGLE_API_KEY não configurada.")
        else:
            try:
                embedder = embedder or GeminiEmbedder(settings)
                generator = generator or GeminiTextGenerator(settings)
            except ProviderError as exc:
                problemas.append(str(exc))

    if not settings.demo_api_key_value:
        problemas.append("DEMO_API_KEY não configurada; POST /perguntar fica indisponível.")

    if index is None or embedder is None or generator is None:
        return None, index, problemas
    return RagService(index, embedder, generator, settings), index, problemas


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = getattr(app.state, "settings", None) or get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    rag, index, problemas = build_rag_service(
        settings,
        embedder=getattr(app.state, "embedder", None),
        generator=getattr(app.state, "generator", None),
    )
    for problema in problemas:
        logger.warning("Inicialização incompleta: %s", problema)
    app.state.app_state = AppState(settings=settings, rag=rag, index=index, problemas=problemas)
    app.state.rate_limiter = RateLimiter(
        settings.rate_limit_requests, settings.rate_limit_window_seconds
    )
    yield


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    generator: TextGenerator | None = None,
) -> FastAPI:
    """Cria a aplicação. Os provedores podem ser injetados nos testes."""
    app = FastAPI(
        title="Assistente RAG — Split Payment",
        description=(
            "Responde perguntas em português com base exclusiva no documento indexado, "
            "citando página e trecho."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings or get_settings()
    app.state.embedder = embedder
    app.state.generator = generator
    _register_routes(app)
    return app


def _state(request: Request) -> AppState:
    return request.app.state.app_state


async def _autenticar(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Valida a chave de demonstração em tempo constante."""
    esperada = _state(request).settings.demo_api_key_value
    if not esperada:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Autenticação não configurada no servidor.",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, esperada):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-API-Key ausente ou inválida.",
            headers={"WWW-Authenticate": "X-API-Key"},
        )


async def _limitar(request: Request) -> None:
    origem = request.client.host if request.client else "desconhecido"
    if not await request.app.state.rate_limiter.check(origem):
        janela = int(_state(request).settings.rate_limit_window_seconds)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Limite de requisições excedido. Tente novamente em instantes.",
            headers={"Retry-After": str(janela)},
        )


def _register_routes(app: FastAPI) -> None:
    @app.middleware("http")
    async def registrar_requisicao(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Log operacional: sem corpo da pergunta, sem chaves, sem stack trace."""
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        inicio = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "req=%s %s %s falha inesperada em %.0fms",
                request_id,
                request.method,
                request.url.path,
                (time.perf_counter() - inicio) * 1000,
            )
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "Erro interno."},
            )
        logger.info(
            "req=%s %s %s -> %d em %.0fms",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - inicio) * 1000,
        )
        response.headers["X-Request-ID"] = request_id
        return response

    @app.get("/health", response_model=HealthResponse, tags=["operacao"])
    async def health(request: Request) -> JSONResponse:
        """Informa se a aplicação está pronta. Não chama o provedor de IA."""
        estado = _state(request)
        index = estado.index
        corpo = HealthResponse(
            status="ok" if estado.pronto else "degraded",
            indice_carregado=index is not None,
            documento=index.manifest.document_name if index else None,
            trechos_indexados=len(index.chunks) if index else None,
            detalhes=estado.problemas,
        )
        codigo = status.HTTP_200_OK if estado.pronto else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=codigo, content=corpo.model_dump())

    @app.post(
        "/perguntar",
        response_model=PerguntaResponse,
        dependencies=[Depends(_limitar), Depends(_autenticar)],
        responses={
            401: {"model": ErroResponse},
            422: {"model": ErroResponse},
            429: {"model": ErroResponse},
            502: {"model": ErroResponse},
            503: {"model": ErroResponse},
            504: {"model": ErroResponse},
        },
        tags=["consulta"],
    )
    async def perguntar(payload: PerguntaRequest, request: Request) -> PerguntaResponse:
        """Responde com base no documento indexado e devolve as fontes citadas."""
        estado = _state(request)
        limite = estado.settings.question_max_length
        if len(payload.pergunta) > limite:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"A pergunta excede o limite de {limite} caracteres.",
            )
        if estado.rag is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Serviço indisponível: índice ou provedor de IA não carregado.",
            )

        # A margem cobre embedding da pergunta + geração, ambos sincronos.
        tempo_total = estado.settings.llm_timeout_seconds * 2
        try:
            resultado = await asyncio.wait_for(
                asyncio.to_thread(estado.rag.answer, payload.pergunta),
                timeout=tempo_total,
            )
        except (TimeoutError, ProviderTimeout) as exc:
            logger.warning("Timeout ao responder: %s", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="O provedor de IA não respondeu a tempo.",
            ) from exc
        except ProviderError as exc:
            logger.warning("Falha do provedor: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Falha ao consultar o provedor de IA.",
            ) from exc

        return PerguntaResponse(resposta=resultado.resposta, fontes=resultado.fontes)


app = create_app()
