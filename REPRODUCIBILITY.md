# Reprodutibilidade

Este experimento foi construído para ser reprodutível no nível de *código e
versões de bibliotecas*, e para ser autodescritivo sobre *quando e como* cada
resultado foi produzido. Ele **não** foi construído para produzir saídas
idênticas byte a byte — amostramos de propósito com `temperature = 1.0` e sem
*seed* fixa, porque o objeto de estudo (o Verbalized Sampling) é justamente a
*diversidade* do que o modelo gera. Reproduzir o experimento significa, portanto,
reproduzir o *ambiente e as tendências medidas*, e não as strings exatas.

## Ambiente de referência

As execuções canônicas foram feitas neste ambiente:

| | |
|---|---|
| Data | **2026-05-29** (UTC; veja `created_at` / `evaluation.evaluated_at` em cada resultado) |
| Python | **3.14.5** |
| SO | Linux (`Linux-7.0.10-arch1-1-x86_64-with-glibc2.43`) |
| Gerenciador de ambiente | `uv` (apenas o virtualenv; sem workspace/`pyproject`) |

As versões exatas dos pacotes estão fixadas em
[`requirements.txt`](requirements.txt) (dependências diretas) e congeladas para
toda a árvore transitiva em [`requirements.lock`](requirements.lock).

```bash
uv venv --python 3.14.5 .venv
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
# ou, para a árvore transitiva exata:
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
```

## Parâmetros de decodificação fixos

Enviados **explicitamente** a todo adaptador de LLM (nunca deixados a cargo dos
padrões da API) e registrados em cada resultado sob `input.params`:

| Parâmetro | Valor | Por quê |
|---|---|---|
| `temperature` | `1.0` | Amostrar a distribuição do modelo sem distorção; reduzir esse valor suprimiria justamente a diversidade que queremos medir. |
| `top_p` | `1.0` | Sem truncamento por núcleo (*nucleus*), de modo que toda a distribuição seja alcançável. Fixado explicitamente entre provedores. |
| `seed` | *não definida* | Deliberadamente **não** fixamos uma *seed* — variações entre execuções são esperadas. É repassada apenas se o backend a suportar e uma for fornecida (OpenAI: melhor esforço; Anthropic: sem *seed*). |
| `max_tokens` | `1024` | Folga para uma lista JSON de respostas curtas. |

## O que é registrado para proveniência

Cada arquivo de resultado é autodescritivo, para que uma futura mudança na API
de algum LLM ou uma atualização de biblioteca que altere os números possa ser
identificada por quem for reproduzir:

* **Geração** (`provenance`): versão do Python, plataforma e a versão exata do
  SDK de LLM usado (`openai` / `anthropic`); além do provedor, do modelo e do
  `input` completo (mensagem, *system prompt* efetivamente enviado, `params`,
  `config`).
* **Avaliação** (`evaluation`): `evaluated_at`, o modelo de referência da
  perplexidade e as versões exatas das bibliotecas de métricas (`nltk`,
  `transformers`, `torch`).

## Métricas automáticas

Todas as quatro métricas automáticas sempre rodam, com as bibliotecas fixadas, sem opção de pular, de modo que todos os resultados sejam
comparáveis. Em particular, a perplexidade é calculada **diretamente com
`transformers`** (forward do modelo + entropia cruzada), e *não* via
`evaluate.load("perplexity")`, que baixa um script de métrica não fixado do
HuggingFace Hub em tempo de execução, o que quebraria a reprodutibilidade. O
modelo de referência (`pierreguillou/gpt2-small-portuguese`) é fixado por id e
registrado em cada resultado.

## Pipeline de referência

```bash
python -m scripts -d data/messages.json -p <provedor> --model <modelo>   # gerar
python -m scripts.evaluation results/run_<timestamp>/                    # métricas automáticas
streamlit run scripts/ui.py                                              # métricas manuais
```

O dataset de referência é [`data/messages.json`](data/messages.json): 32
mensagens distribuídas em 8 categorias, em português do Brasil.
