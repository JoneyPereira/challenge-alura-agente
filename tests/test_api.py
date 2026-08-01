"""Contrato HTTP, autenticação, limites e tratamento de erros."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.config import Settings
from src.documents import Chunk
from src.main import create_app
from src.providers import ProviderError, ProviderTimeout
from src.rag import RECUSA_PADRAO
from src.vectorstore import VectorIndex
from tests.conftest import FakeEmbedder, FakeGenerator

CHAVE = "chave-demo-de-teste"
CABECALHO = {"X-API-Key": CHAVE}


def _resposta(texto: str, trechos: list[str]) -> str:
    return json.dumps({"resposta": texto, "trechos_utilizados": trechos}, ensure_ascii=False)


def _cliente(
    settings: Settings, generator: FakeGenerator, *, com_indice: bool = True
) -> Iterator[TestClient]:
    app = create_app(settings, embedder=FakeEmbedder(), generator=generator)
    with TestClient(app, raise_server_exceptions=False) as client:
        if not com_indice:
            estado = app.state.app_state
            estado.rag = None
            estado.index = None
            estado.problemas = ["Índice não carregado."]
        yield client


@pytest.fixture
def settings_com_indice(settings: Settings, indice: VectorIndex) -> Settings:
    indice.save(settings.index_path)
    return settings


@pytest.fixture
def generator(chunks: list[Chunk]) -> FakeGenerator:
    return FakeGenerator(_resposta("São 1.000 transações por requisição.", [chunks[0].chunk_id]))


@pytest.fixture
def client(settings_com_indice: Settings, generator: FakeGenerator) -> Iterator[TestClient]:
    yield from _cliente(settings_com_indice, generator)


def test_health_ok_quando_indice_e_provedores_carregados(client: TestClient):
    resposta = client.get("/health")

    assert resposta.status_code == 200
    corpo = resposta.json()
    assert corpo["status"] == "ok"
    assert corpo["indice_carregado"] is True
    assert corpo["documento"] == "manual.pdf"
    assert corpo["trechos_indexados"] == 3
    assert corpo["detalhes"] == []


def test_health_degradado_quando_o_indice_nao_existe(settings: Settings, generator: FakeGenerator):
    for client in _cliente(settings, generator):
        resposta = client.get("/health")

        assert resposta.status_code == 503
        corpo = resposta.json()
        assert corpo["status"] == "degraded"
        assert corpo["indice_carregado"] is False
        assert any("Índice incompleto" in detalhe for detalhe in corpo["detalhes"])


def test_health_nao_chama_o_provedor(client: TestClient, generator: FakeGenerator):
    client.get("/health")

    assert generator.chamadas == []


def test_perguntar_responde_com_fontes(client: TestClient, chunks: list[Chunk]):
    resposta = client.post("/perguntar", json={"pergunta": chunks[0].text}, headers=CABECALHO)

    assert resposta.status_code == 200
    corpo = resposta.json()
    assert corpo["resposta"] == "São 1.000 transações por requisição."
    assert corpo["fontes"] == [
        {
            "arquivo": "manual.pdf",
            "pagina": 4,
            "trecho": chunks[0].text,
            "chunk_id": chunks[0].chunk_id,
        }
    ]


def test_perguntar_fora_do_escopo_recusa_sem_fontes(
    settings_com_indice: Settings, chunks: list[Chunk]
):
    generator = FakeGenerator(_resposta(RECUSA_PADRAO, []))
    for client in _cliente(settings_com_indice, generator):
        resposta = client.post(
            "/perguntar",
            json={"pergunta": "Qual é a alíquota do IBS em 2027?"},
            headers=CABECALHO,
        )

        assert resposta.status_code == 200
        assert resposta.json() == {"resposta": RECUSA_PADRAO, "fontes": []}


def test_perguntar_sem_chave_retorna_401(client: TestClient):
    resposta = client.post("/perguntar", json={"pergunta": "Quantas transações?"})

    assert resposta.status_code == 401
    assert "X-API-Key" in resposta.json()["detail"]


def test_perguntar_com_chave_errada_retorna_401(client: TestClient):
    resposta = client.post(
        "/perguntar",
        json={"pergunta": "Quantas transações?"},
        headers={"X-API-Key": "chave-invalida"},
    )

    assert resposta.status_code == 401


def test_perguntar_com_pergunta_acima_do_limite_retorna_422(
    client: TestClient, settings_com_indice: Settings
):
    excedente = "a" * (settings_com_indice.question_max_length + 1)

    resposta = client.post("/perguntar", json={"pergunta": excedente}, headers=CABECALHO)

    assert resposta.status_code == 422
    assert str(settings_com_indice.question_max_length) in resposta.json()["detail"]


@pytest.mark.parametrize("payload", [{}, {"pergunta": ""}, {"pergunta": "ab"}])
def test_perguntar_com_corpo_invalido_retorna_422(client: TestClient, payload: dict):
    resposta = client.post("/perguntar", json=payload, headers=CABECALHO)

    assert resposta.status_code == 422


def test_perguntar_sem_indice_retorna_503(settings: Settings, generator: FakeGenerator):
    for client in _cliente(settings, generator, com_indice=False):
        resposta = client.post(
            "/perguntar", json={"pergunta": "Quantas transações?"}, headers=CABECALHO
        )

        assert resposta.status_code == 503
        assert "indisponível" in resposta.json()["detail"]


def test_perguntar_sem_chave_de_demonstracao_configurada_retorna_503(
    settings_com_indice: Settings, generator: FakeGenerator
):
    sem_chave = settings_com_indice.model_copy(update={"demo_api_key": None})
    for client in _cliente(sem_chave, generator):
        resposta = client.post(
            "/perguntar", json={"pergunta": "Quantas transações?"}, headers=CABECALHO
        )

        assert resposta.status_code == 503


def test_timeout_do_provedor_retorna_504(settings_com_indice: Settings):
    class GeradorLento(FakeGenerator):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise ProviderTimeout("sem resposta")

    for client in _cliente(settings_com_indice, GeradorLento()):
        resposta = client.post(
            "/perguntar", json={"pergunta": "Quantas transações?"}, headers=CABECALHO
        )

        assert resposta.status_code == 504
        assert "stack" not in resposta.text.lower()


def test_falha_do_provedor_retorna_502_sem_expor_detalhes(settings_com_indice: Settings):
    class GeradorQuebrado(FakeGenerator):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise ProviderError("chave AIzaSyDETALHE rejeitada pelo provedor")

    for client in _cliente(settings_com_indice, GeradorQuebrado()):
        resposta = client.post(
            "/perguntar", json={"pergunta": "Quantas transações?"}, headers=CABECALHO
        )

        assert resposta.status_code == 502
        assert "AIzaSy" not in resposta.text


def test_rate_limit_retorna_429_com_retry_after(
    settings_com_indice: Settings, generator: FakeGenerator
):
    limitado = settings_com_indice.model_copy(
        update={"rate_limit_requests": 2, "rate_limit_window_seconds": 60}
    )
    for client in _cliente(limitado, generator):
        corpo = {"pergunta": "Quantas transações?"}
        assert client.post("/perguntar", json=corpo, headers=CABECALHO).status_code == 200
        assert client.post("/perguntar", json=corpo, headers=CABECALHO).status_code == 200

        excedida = client.post("/perguntar", json=corpo, headers=CABECALHO)

        assert excedida.status_code == 429
        assert excedida.headers["Retry-After"] == "60"


def test_resposta_inclui_identificador_de_requisicao(client: TestClient):
    resposta = client.get("/health")

    assert resposta.headers["X-Request-ID"]


def test_openapi_documenta_os_dois_endpoints(client: TestClient):
    caminhos = client.get("/openapi.json").json()["paths"]

    assert set(caminhos) == {"/health", "/perguntar"}
