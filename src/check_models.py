"""Confirma que os modelos configurados continuam disponíveis na conta atual.

O planejamento exige essa checagem antes da implementação e de cada novo deploy,
porque identificadores de modelo mudam com o tempo:

    python -m src.check_models
"""

from __future__ import annotations

import sys

from src.config import Settings, get_settings


def listar_modelos(settings: Settings) -> list[tuple[str, list[str]]]:
    """Devolve (nome, ações suportadas) de cada modelo visível para a chave."""
    api_key = settings.google_api_key_value
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY não configurada.")

    from google import genai

    client = genai.Client(api_key=api_key)
    modelos: list[tuple[str, list[str]]] = []
    for modelo in client.models.list():
        nome = (getattr(modelo, "name", "") or "").removeprefix("models/")
        acoes = list(getattr(modelo, "supported_actions", None) or [])
        modelos.append((nome, acoes))
    return sorted(modelos)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    try:
        modelos = listar_modelos(settings)
    except Exception as exc:
        print(f"Falha ao consultar os modelos: {exc}", file=sys.stderr)
        return 1

    disponiveis = {nome for nome, _ in modelos}
    print(f"{len(modelos)} modelos visíveis para esta chave.\n")

    faltando = []
    for rotulo, configurado in (
        ("CHAT_MODEL", settings.chat_model),
        ("EMBEDDING_MODEL", settings.embedding_model),
    ):
        situacao = "disponível" if configurado in disponiveis else "NÃO ENCONTRADO"
        print(f"{rotulo}={configurado}: {situacao}")
        if configurado not in disponiveis:
            faltando.append(configurado)

    if faltando:
        print("\nModelos candidatos:")
        for nome, acoes in modelos:
            if "generateContent" in acoes or "embedContent" in acoes:
                print(f"  {nome} ({', '.join(acoes)})")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
