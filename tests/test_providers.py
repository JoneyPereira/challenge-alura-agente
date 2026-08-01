"""Adaptadores do provedor: pré-requisitos, classificação de erro e extração de texto."""

from __future__ import annotations

import pytest

from src.check_models import listar_modelos
from src.config import Settings
from src.providers import (
    GeminiEmbedder,
    GeminiTextGenerator,
    ProviderError,
    RetryPolicy,
    _call_with_retry,
    _is_retryable,
    _looks_like_timeout,
    _message_to_text,
    _server_retry_delay,
)

# Erros reais do free tier do Gemini, reduzidos ao que importa para a classificação.
ERRO_POR_MINUTO = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: embed_content_free_tier_requests, "
    "quotaId: EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier. "
    "Please retry in 46.8s. 'retryDelay': '46s'"
)
ERRO_POR_DIA = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: embed_content_free_tier_requests, "
    "quotaId: EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier. "
    "Please retry in 54.5s. 'retryDelay': '54s'"
)


@pytest.fixture
def sem_chave(settings: Settings) -> Settings:
    return settings.model_copy(update={"google_api_key": None})


def test_embedder_exige_chave_configurada(sem_chave: Settings):
    with pytest.raises(ProviderError, match="GOOGLE_API_KEY"):
        GeminiEmbedder(sem_chave)


def test_gerador_exige_chave_configurada(sem_chave: Settings):
    with pytest.raises(ProviderError, match="GOOGLE_API_KEY"):
        GeminiTextGenerator(sem_chave)


def test_check_models_exige_chave_configurada(sem_chave: Settings):
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        listar_modelos(sem_chave)


@pytest.mark.parametrize(
    ("erro", "esperado"),
    [
        (TimeoutError("estourou"), True),
        (RuntimeError("Deadline Exceeded: timeout"), True),
        (RuntimeError("cota excedida"), False),
    ],
)
def test_classificacao_de_timeout(erro: Exception, esperado: bool):
    assert _looks_like_timeout(erro) is esperado


class _Mensagem:
    def __init__(self, content: object) -> None:
        self.content = content


@pytest.mark.parametrize(
    ("mensagem", "esperado"),
    [
        (_Mensagem("texto simples"), "texto simples"),
        (_Mensagem([{"type": "text", "text": "parte 1"}, {"text": " parte 2"}]), "parte 1 parte 2"),
        (_Mensagem(42), "42"),
    ],
)
def test_extracao_de_texto_da_mensagem(mensagem: _Mensagem, esperado: str):
    assert _message_to_text(mensagem) == esperado


@pytest.mark.parametrize(
    "raciocinio",
    [
        {"type": "thinking", "thinking": "o usuario quer {algo}"},
        {"type": "reasoning", "text": "preciso montar {chaves}"},
        {"type": "text", "text": "rascunho com {chave}", "thought": True},
    ],
)
def test_extracao_ignora_blocos_de_raciocinio(raciocinio: dict):
    """Modelos com raciocínio devolvem blocos extras que não são a resposta."""
    mensagem = _Mensagem([raciocinio, {"type": "text", "text": '{"resposta": "ok"}'}])

    assert _message_to_text(mensagem) == '{"resposta": "ok"}'


@pytest.mark.parametrize(
    ("erro", "esperado"),
    [
        (RuntimeError(ERRO_POR_MINUTO), True),
        (RuntimeError("503 UNAVAILABLE: modelo sobrecarregado"), True),
        # A cota diária não se resolve esperando segundos: insistir só gasta tentativas.
        (RuntimeError(ERRO_POR_DIA), False),
        (TimeoutError("estourou"), False),
        (RuntimeError("400 INVALID_ARGUMENT"), False),
    ],
)
def test_classificacao_de_falha_transitoria(erro: Exception, esperado: bool):
    assert _is_retryable(erro) is esperado


def test_espera_sugerida_pelo_servidor_e_respeitada_no_modo_lote(settings: Settings):
    erro = RuntimeError(ERRO_POR_MINUTO)
    lote = RetryPolicy.batch(settings)
    interativa = RetryPolicy.interactive(settings)

    assert _server_retry_delay(erro) == pytest.approx(46.0)
    assert lote.delay_for(1, erro) == pytest.approx(47.0)
    # A política interativa não espera meio minuto dentro de uma requisição HTTP.
    assert interativa.delay_for(1, erro) <= 4.0


def test_retry_insiste_em_falha_transitoria_e_devolve_o_resultado(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("src.providers.time.sleep", lambda _: None)
    tentativas: list[int] = []

    def operacao() -> str:
        tentativas.append(1)
        if len(tentativas) < 3:
            raise RuntimeError(ERRO_POR_MINUTO)
        return "pronto"

    politica = RetryPolicy(max_attempts=4, base_delay=0.0, max_delay=0.0)

    assert _call_with_retry(operacao, politica, "teste") == "pronto"
    assert len(tentativas) == 3


def test_retry_nao_insiste_em_falha_permanente(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("src.providers.time.sleep", lambda _: None)
    tentativas: list[int] = []

    def operacao() -> str:
        tentativas.append(1)
        raise RuntimeError(ERRO_POR_DIA)

    with pytest.raises(RuntimeError, match="PerDay"):
        _call_with_retry(operacao, RetryPolicy(max_attempts=5, base_delay=0.0), "teste")

    assert len(tentativas) == 1


def test_configuracao_recusa_overlap_maior_que_o_chunk():
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(_env_file=None, chunk_size=500, chunk_overlap=500)


def test_configuracao_resolve_caminhos_relativos_a_raiz_do_projeto():
    configuracao = Settings(_env_file=None)

    assert configuracao.index_path.is_absolute()
    assert configuracao.document_file.is_absolute()
    assert configuracao.document_file.name.endswith(".pdf")


def test_segredos_nao_aparecem_na_representacao_da_configuracao():
    configuracao = Settings(
        _env_file=None, google_api_key="AIzaSySEGREDO", demo_api_key="demo-SEGREDO"
    )

    assert "AIzaSySEGREDO" not in repr(configuracao)
    assert "demo-SEGREDO" not in repr(configuracao)
    assert configuracao.google_api_key_value == "AIzaSySEGREDO"
