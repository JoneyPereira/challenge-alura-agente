"""Adaptadores do provedor: pré-requisitos, classificação de erro e extração de texto."""

from __future__ import annotations

import pytest

from src.check_models import listar_modelos
from src.config import Settings
from src.providers import (
    GeminiEmbedder,
    GeminiTextGenerator,
    ProviderError,
    _looks_like_timeout,
    _message_to_text,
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
