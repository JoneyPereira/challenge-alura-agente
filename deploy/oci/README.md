# Deploy em uma VM OCI

Este roteiro usa uma VM Ubuntu Ampere A1 (`linux/arm64`) e expõe a API na porta
8000 para a demonstração. A disponibilidade da forma Always Free varia por região.

## 0. Antes de provisionar

Valide o build ARM64 na sua máquina, antes de gastar tempo com a VM:

```bash
docker build --platform linux/arm64 -t assistente-rag-split-payment:local .
```

`faiss-cpu` publica wheel `abi3` para `manylinux_2_28_aarch64`, compatível com a
imagem `python:3.12-slim`. Se uma versão futura deixar de publicá-la, o build
falha aqui e não no meio do deploy.

Esse build foi executado e concluído em 2026-08-01 (Docker 29.5.3): imagem
`linux/arm64` de 111 MB.

Confirme também que os modelos configurados existem para a sua chave:

```bash
python -m src.check_models
```

## 1. Criar a VM

Na região principal da tenancy:

1. Crie uma instância `VM.Standard.A1.Flex` com Ubuntu.
2. Aloque no máximo os recursos cobertos pelo Always Free da tenancy.
3. Atribua IP público e guarde a chave SSH.
4. Na Security List ou Network Security Group, permita TCP 8000 apenas das redes
   que precisarão avaliar a API. Restrinja SSH/22 ao seu IP.

Se ocorrer `Out of host capacity`, tente outro domínio de disponibilidade ou uma
nova janela. Uma forma paga só deve ser usada com orçamento e alerta configurados.

## 2. Preparar o host

Conecte por SSH e instale Docker conforme a documentação oficial da distribuição.
Em seguida, clone o projeto:

```bash
git clone https://github.com/JoneyPereira/challenge-alura-agente.git
cd challenge-alura-agente
cp .env.example .env
```

Edite `.env` e defina, no mínimo:

```dotenv
GOOGLE_API_KEY=<chave-gemini>
DEMO_API_KEY=<chave-longa-e-aleatoria>
```

Uma chave de demonstração pode ser gerada com `openssl rand -hex 32`. Restrinja a
leitura do arquivo com `chmod 600 .env`.

## 3. Build, ingestão e inicialização

```bash
docker compose build
docker compose --profile tools run --rm ingest
docker compose up -d api
docker compose ps
docker compose logs --tail=100 api
```

O índice fica em um volume Docker e não é recriado a cada reinicialização da API.

## 4. Validar externamente

```bash
curl http://<IP-PUBLICO>:8000/health

curl -X POST http://<IP-PUBLICO>:8000/perguntar \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: <DEMO_API_KEY>' \
  -d '{"pergunta":"Quantas transações podem ser enviadas por requisição?"}'
```

O `/health` só retorna HTTP 200 quando índice, embeddings e LLM foram carregados.

## 5. Segurança e encerramento

- Não envie `.env` ao Git nem inclua segredos em screenshots.
- Para exposição prolongada, use domínio e proxy reverso com HTTPS na porta 443.
- Remova a regra pública ou desligue a VM após a avaliação.
- Monitore o uso da API Gemini e os limites da tenancy.
- Instâncias Always Free ociosas podem estar sujeitas às políticas de recuperação
  vigentes da Oracle.

