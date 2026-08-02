"""Composição do serviço de RAG, compartilhada pela API e pela interface Streamlit.

Carregar o índice e instanciar os provedores é a mesma operação nos dois pontos de
entrada. Manter isso aqui evita que a interface dependa do módulo da API — e, por
consequência, do FastAPI — só para montar o serviço.
"""

from __future__ import annotations

from src.config import Settings
from src.providers import (
    Embedder,
    GeminiEmbedder,
    GeminiTextGenerator,
    ProviderError,
    TextGenerator,
)
from src.rag import RagService
from src.vectorstore import VectorIndex, VectorIndexError


def build_rag_service(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    generator: TextGenerator | None = None,
) -> tuple[RagService | None, VectorIndex | None, list[str]]:
    """Carrega índice e provedores, acumulando o que impede o serviço de responder.

    Os problemas são devolvidos em vez de levantados para que o chamador possa
    relatar tudo o que falta de uma vez, em vez de falhar no primeiro obstáculo.
    """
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

    if index is None or embedder is None or generator is None:
        return None, index, problemas
    return RagService(index, embedder, generator, settings), index, problemas
