"""Interface Streamlit de consulta ao documento indexado.

Ponto de entrada do deploy no Streamlit Community Cloud. A aplicação é uma camada
fina sobre o mesmo `RagService` usado pela API: o índice FAISS versionado é
carregado do disco e nenhuma reindexação acontece em tempo de execução.

Rodar localmente:

    streamlit run app.py
"""

from __future__ import annotations

import logging
import os

import streamlit as st

st.set_page_config(
    page_title="Assistente RAG — Split Payment",
    page_icon="📄",
    layout="centered",
)

PERGUNTAS_SUGERIDAS = [
    "Quais são os três passos do envio do Informe de Segregação?",
    "O que a Plataforma devolve quando nenhuma mensagem surge até o timeout da consulta?",
    "Em quais status HTTP a plataforma retorna o header Retry-After?",
]


def _exportar_segredos() -> None:
    """Publica os segredos do Streamlit como variáveis de ambiente.

    `Settings` lê apenas do ambiente e do `.env`, o que mantém a configuração
    independente do Streamlit. No Community Cloud não existe `.env`: os valores
    chegam por `st.secrets` e precisam ser repassados antes do primeiro
    `get_settings()`. Um valor já presente no ambiente tem precedência.
    """
    try:
        itens = list(st.secrets.items())
    except Exception:
        # Sem arquivo de segredos: cenário normal em desenvolvimento local com .env.
        return
    for chave, valor in itens:
        if isinstance(valor, str):
            os.environ.setdefault(chave, valor)


_exportar_segredos()

from src.config import get_settings  # noqa: E402  (depende dos segredos exportados acima)
from src.providers import ProviderError, ProviderTimeout  # noqa: E402
from src.rag import Answer  # noqa: E402
from src.service import build_rag_service  # noqa: E402


@st.cache_resource(show_spinner="Carregando o índice do documento...")
def carregar_servico():
    """Carrega índice e provedores uma única vez por processo.

    O índice já vem indexado no repositório, então o custo aqui é ler o arquivo —
    não há chamadas de embedding no start.
    """
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    return build_rag_service(settings)


def renderizar_fontes(fontes) -> None:
    """Mostra os trechos que sustentam a resposta, com página e identificador."""
    if not fontes:
        return
    with st.expander(f"Fontes no documento ({len(fontes)})"):
        for fonte in fontes:
            st.markdown(f"**Página {fonte.pagina}** — `{fonte.chunk_id}`")
            st.caption(fonte.trecho)


def responder(rag, pergunta: str) -> Answer | None:
    """Executa a consulta traduzindo falhas do provedor em mensagens de interface."""
    try:
        return rag.answer(pergunta)
    except ProviderTimeout:
        st.error("O provedor de IA não respondeu a tempo. Tente novamente em instantes.")
    except ProviderError as exc:
        st.error(f"Falha ao consultar o provedor de IA: {exc}")
    return None


def renderizar_barra_lateral(index, settings) -> None:
    st.sidebar.header("Documento indexado")
    if index is None:
        st.sidebar.warning("Índice não carregado.")
        return
    manifesto = index.manifest
    st.sidebar.markdown(f"`{manifesto.document_name}`")
    st.sidebar.markdown(
        f"- {manifesto.pages} páginas\n"
        f"- {manifesto.chunk_count} trechos indexados\n"
        f"- Indexado em {manifesto.created_at[:10]}"
    )
    st.sidebar.header("Configuração")
    st.sidebar.markdown(
        f"- Resposta: `{settings.chat_model}`\n"
        f"- Embeddings: `{manifesto.embedding_model}`\n"
        f"- Trechos recuperados por pergunta: {settings.retrieval_k}"
    )
    st.sidebar.caption(
        "O agente responde apenas com base neste documento e cita a página de origem. "
        "Quando a informação não está no texto, ele recusa em vez de inventar."
    )


def main() -> None:
    st.title("📄 Assistente RAG — Split Payment")
    st.caption(
        "Perguntas em linguagem natural sobre o Manual de Integração da Plataforma "
        "Pública de Split Payment, respondidas com citação da página de origem."
    )

    settings = get_settings()
    rag, index, problemas = carregar_servico()
    renderizar_barra_lateral(index, settings)

    if rag is None:
        st.error("A aplicação não está pronta para responder:")
        for problema in problemas:
            st.markdown(f"- {problema}")
        st.stop()

    if "historico" not in st.session_state:
        st.session_state.historico = []

    for mensagem in st.session_state.historico:
        with st.chat_message(mensagem["autor"]):
            st.markdown(mensagem["texto"])
            renderizar_fontes(mensagem.get("fontes"))

    if not st.session_state.historico:
        st.markdown("**Sugestões para começar:**")
        for sugestao in PERGUNTAS_SUGERIDAS:
            st.markdown(f"- {sugestao}")

    pergunta = st.chat_input("Digite sua pergunta sobre o documento...")
    if not pergunta:
        return

    pergunta = pergunta.strip()
    if len(pergunta) > settings.question_max_length:
        st.warning(f"A pergunta excede o limite de {settings.question_max_length} caracteres.")
        return

    st.session_state.historico.append({"autor": "user", "texto": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"), st.spinner("Consultando o documento..."):
        resultado = responder(rag, pergunta)
        if resultado is None:
            return
        st.markdown(resultado.resposta)
        renderizar_fontes(resultado.fontes)

    st.session_state.historico.append(
        {"autor": "assistant", "texto": resultado.resposta, "fontes": resultado.fontes}
    )


if __name__ == "__main__":
    main()
