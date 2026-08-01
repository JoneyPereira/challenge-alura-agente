# syntax=docker/dockerfile:1.7
# Imagem multi-stage. O runtime nao contem toolchain de build nem segredos.
# 3.12 e o piso real: numpy 2.5.1 exige >=3.12 e nao publica wheel para cp311.
ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY requirements.txt ./

# O certificado corporativo, quando informado, vale apenas para este estagio:
#   docker build --secret id=corporate_ca,src=/caminho/ca.crt .
RUN --mount=type=secret,id=corporate_ca,required=false \
    set -eu; \
    if [ -s /run/secrets/corporate_ca ]; then \
        cp /run/secrets/corporate_ca /usr/local/share/ca-certificates/corporate.crt; \
        update-ca-certificates; \
        export PIP_CERT=/etc/ssl/certs/ca-certificates.crt; \
    fi; \
    python -m venv /opt/venv; \
    /opt/venv/bin/pip install -r requirements.txt


FROM python:${PYTHON_VERSION}-slim AS runtime

# HOME aponta para /tmp porque /app fica somente leitura em producao: qualquer
# cache de biblioteca precisa cair no tmpfs montado pelo compose.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    INDEX_DIR=/app/storage/faiss \
    HOME=/tmp

RUN groupadd --system app && useradd --system --gid app --home-dir /app app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app src ./src
COPY --chown=app:app data ./data
# O volume e montado em /app/storage, e nao em /app/storage/faiss: a ingestao
# troca o diretorio do indice por rename, o que nao funciona sobre um mount point.
RUN install -d -o app -g app /app/storage /app/storage/faiss

USER app
EXPOSE 8000

# /health nao chama o provedor de IA; so confirma indice e clientes carregados.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
