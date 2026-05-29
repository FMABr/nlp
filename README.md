# TP 1 - Assistente de Rascunho de Respostas com *Verbalized Sampling*

Um pequeno pipeline funcional de LLMs, para avaliar sistematicamente a técnica
de *prompting* **Verbalized Sampling** aplicada a um assistente de *respostas
sugeridas* (no estilo WhatsApp / Microsoft Teams): a partir da última mensagem
que o usuário recebeu, o assistente sugere respostas curtas que o usuário
poderia enviar de volta. Todo o experimento roda em português do Brasil.

Para cada mensagem recebida, o pipeline executa três estratégias de *prompting*,
todas compartilhando o mesmo *system prompt*, e registra cada sugestão junto da
entrada que a gerou:

| Modo (`method`) | Estratégia | Chamadas ao LLM |
|---|---|---|
| `direct` | Baseline A - o prompt *Direct* repetido como conversas independentes, acumulando as respostas individuais | `num_suggestions` |
| `sequence` | Baseline B - o prompt *Sequence* pedindo todas as respostas de uma vez | 1 |
| `verbalized_sampling` | O prompt *Verbalized Sampling*: respostas em JSON com probabilidades verbalizadas (com ajuste opcional de probabilidade) | 1 |

Os *templates* de prompt são traduções para pt-BR dos usados no artigo original
do Verbalized Sampling.

---

## Como executar o experimento (passo a passo)

Esta seção descreve **exatamente** como gerar resultados do zero, de forma que
qualquer pessoa reproduza o experimento nas mesmas condições em que ele foi
conduzido. Para os detalhes e a justificativa de cada escolha de
reprodutibilidade, veja [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

> **Importante:** as versões de Python e das bibliotecas são fixadas de
> propósito. Use exatamente as versões indicadas - não troque por *ranges* nem
> por versões mais novas, ou os resultados podem divergir.

### 0. Pré-requisitos

- [`uv`](https://docs.astral.sh/uv/) instalado (gerencia o ambiente virtual).
- **Python 3.14.5** (o `uv` baixa essa versão automaticamente, se necessário).
- Uma chave de API do provedor de LLM que você for usar (OpenAI, Anthropic ou
  NVIDIA NIM), *ou* um servidor local compatível com a API da OpenAI (Ollama,
  vLLM, LM Studio, ...). Para apenas testar o pipeline, não é preciso chave
  nenhuma - use o backend `echo`.

### 1. Obtenha o projeto e crie o ambiente

```bash
git clone <url-do-repositorio> nlp && cd nlp

# Cria o ambiente virtual local com a versão de Python de referência:
uv venv --python 3.14.5 .venv

# Instala as dependências em suas versões EXATAS (torch em build de CPU):
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

> Para reproduzir também toda a árvore transitiva de dependências, use
> `requirements.lock` no lugar de `requirements.txt`.

A partir daqui, todos os comandos usam o Python do ambiente virtual
(`.venv/bin/python`). Se preferir, ative o ambiente com
`source .venv/bin/activate` e use apenas `python`.

### 2. Configure as credenciais do backend

Copie o modelo de variáveis de ambiente e preencha as chaves do backend que vai
usar:

```bash
cp .env.example .env
# edite .env e preencha, por exemplo, OPENAI_API_KEY=...  (e/ou ANTHROPIC_API_KEY=...)
```

O arquivo `.env` é carregado automaticamente. Variáveis suportadas:
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `ANTHROPIC_API_KEY`,
`ANTHROPIC_MODEL`, `NVIDIA_API_KEY`, `NVIDIA_MODEL`, `NVIDIA_BASE_URL`.

### 3. (Opcional) Teste rápido sem API

Antes de gastar chamadas de API, confirme que tudo funciona com o backend falso
`echo`, que não precisa de chave nem de rede:

```bash
.venv/bin/python -m scripts -m "oi, consegue me buscar hoje depois da aula?"
```

Você verá as três estratégias gerando sugestões (de mentira) e um arquivo de
resultado salvo em `results/`.

### 4. Gere os resultados (dataset completo)

Este é o passo principal. Ele percorre as **32 mensagens** de avaliação (8
categorias × 4) em `data/messages.json` e, para cada uma, executa os três modos:

```bash
# Exemplo com OpenAI (escolha o modelo e ANOTE qual usou):
.venv/bin/python -m scripts -d data/messages.json -p openai --model gpt-4o-mini

# Exemplo com Anthropic:
.venv/bin/python -m scripts -d data/messages.json -p anthropic --model claude-opus-4-8

# Exemplo com NVIDIA NIM (escolha o modelo e ANOTE qual usou):
.venv/bin/python -m scripts -d data/messages.json -p nvidia --model meta/llama-3.1-8b-instruct

# Exemplo apontando para um servidor local compatível com OpenAI (ex.: Ollama):
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama \
  .venv/bin/python -m scripts -d data/messages.json -p openai --model llama3.1
```

Os resultados de uma varredura completa vão para uma pasta
`results/run_<timestamp>/` (ou `run_<timestamp>_<run-label>/` com `--run-label`),
com **um arquivo JSON por mensagem**. Cada arquivo já registra a *proveniência*
da geração (data, versão do Python/SO, versão do SDK do LLM) e os parâmetros de
decodificação usados.

> **Limites de taxa (importante para provedores hospedados como o NVIDIA NIM):**
> uma varredura faz `32 × (5 + 1 + 1) = 224` chamadas por modelo. Para não
> estourar o limite de requisições do provedor, use `--min-interval <segundos>`
> (espaçamento mínimo entre chamadas) e, opcionalmente, `--run-label <modelo>`
> para separar os resultados por modelo. Erros 429/5xx são automaticamente
> repetidos com *backoff* exponencial (`--max-retries`). Execute **um modelo de
> cada vez** para manter a taxa de requisições sob controle.

> **Para reprodutibilidade, NÃO altere os parâmetros de decodificação.** Os
> valores de referência (`temperature = 1.0`, `top_p = 1.0`, sem *seed* fixa)
> são os padrões - basta não passar `--temperature`, `--num-suggestions` etc.
> Variar as respostas entre execuções é esperado e desejado (é justamente o que
> o Verbalized Sampling busca medir).

### 5. Calcule as métricas automáticas

Este passo lê os arquivos gerados e adiciona as quatro métricas automáticas
(Jaccard, Self-BLEU, Distinct-N e perplexidade), além de registrar a
proveniência da avaliação (data e versões das bibliotecas):

```bash
# Avalia tudo o que estiver em results/:
.venv/bin/python -m scripts.evaluation

# Ou aponte para a varredura específica:
.venv/bin/python -m scripts.evaluation results/run_<timestamp>/
```

> Na **primeira** execução, o modelo de referência de perplexidade
> (`pierreguillou/gpt2-small-portuguese`, ~500 MB) é baixado uma única vez e
> fica em cache. É preciso conexão à internet nesse momento.

### 6. Avalie as métricas manuais (interface gráfica)

As quatro métricas reportadas por humanos (utilidade, coerência, fidelidade à
mensagem original e adequação ao tom) são preenchidas em uma interface Streamlit:

```bash
.venv/bin/streamlit run scripts/ui.py
```

A interface mostra a mensagem original e sua categoria e, para cada sugestão,
um controle deslizante de **1 a 5** por métrica. Ao salvar, as notas são
gravadas na chave `manual` de cada sugestão, **sem** alterar as métricas
automáticas. Há um "modo cego" para ocultar o método e as métricas automáticas
durante a avaliação, reduzindo viés.

### 7. Gere o resumo consolidado

Agrega todos os resultados avaliados em uma tabela por modelo × modo (média de
cada métrica sobre as 32 mensagens) e salva em `results/`:

```bash
.venv/bin/python -m scripts.summary
```

Isso escreve `results/summary.json` (legível por máquina) e `results/summary.md`
(tabela legível por humanos). As colunas das métricas manuais ficam vazias (`—`)
até serem preenchidas pela interface; basta reexecutar este passo depois para
incorporá-las.

### 8. Pronto: onde estão os resultados

Cada arquivo em `results/` é autocontido e reúne, lado a lado: a entrada, as
sugestões de cada modo, e **todas as oito métricas** (as quatro automáticas e as
quatro manuais), além dos blocos de proveniência. O panorama comparativo fica em
`results/summary.md`. Veja o formato em [Formato dos resultados](#formato-dos-resultados).

---

## Referência da linha de comando

### Geração - `python -m scripts`

Fonte da entrada (escolha uma): `-m/--message "<texto>"`, `-i/--input <arquivo.json>`,
ou `-d/--dataset <arquivo.json>`.

| Opção | Descrição |
|---|---|
| `-p, --provider` | Backend de LLM: `echo`, `openai`, `anthropic`, `nvidia` (padrão: `echo`). |
| `--model` | Sobrescreve o nome do modelo do provedor. |
| `--system` | Sobrescreve o *system prompt* compartilhado. |
| `--mode` | Modo(s) a executar; repetível. Padrão: todos. |
| `-n, --num-suggestions` | Sugestões por mensagem (padrão: 5). |
| `--target-words` | Tamanho aproximado de cada sugestão, em palavras (padrão: 15). |
| `--probability-tuning` | Teto de probabilidade do Verbalized Sampling (menor → mais diverso). |
| `--temperature`, `--max-tokens`, `--seed` | Parâmetros de decodificação (mantenha os padrões para reproduzir). |
| `--min-interval` | Intervalo mínimo (segundos) entre chamadas ao LLM, para respeitar limites de taxa do provedor (padrão: 0; recomendado só para `echo`). |
| `--max-retries` | Tentativas por chamada em erros de limite de taxa/5xx, com *backoff* exponencial (padrão: 5). |
| `--run-label` | Rótulo para a pasta da varredura (ex.: o nome do modelo). |
| `--no-save` | Não escreve o resultado em disco. |
| `--list-providers`, `--list-modes` | Lista os backends/modos disponíveis e sai. |

### Métricas automáticas - `python -m scripts.evaluation`

| Opção | Descrição |
|---|---|
| `paths...` | Arquivos ou pastas de resultado (padrão: tudo em `results/`). |
| `--perplexity-model` | LM de referência para a perplexidade (padrão: `pierreguillou/gpt2-small-portuguese`). |

As quatro métricas automáticas **sempre** rodam, com as bibliotecas fixadas - não
há opção para pular nenhuma, de modo que todos os resultados sejam comparáveis.

| Métrica | Mede | Biblioteca |
|---|---|---|
| Jaccard | sobreposição lexical entre as respostas | NLTK |
| Self-BLEU | repetição entre as respostas | NLTK |
| Distinct-1/2 | variedade lexical | NLTK |
| Perplexidade | fluência / naturalidade | `transformers` (forward do modelo + entropia cruzada) |

A perplexidade é calculada **diretamente** com `transformers` (e não via
`evaluate.load`, que baixa um script de métrica não fixado do Hub em tempo de
execução); o modelo de referência é fixado por id e registrado em cada resultado.

---

## Formato dos resultados

Todas as métricas ficam junto das respostas no JSON do resultado, por exemplo:

```json
"verbalized_sampling": {
  "suggestions": [
    {"text": "...", "probability": 0.4,
     "metrics": {"self_bleu": 0.21, "perplexity": 38.7},
     "manual": {"usefulness": 4, "coherence": 5, "faithfulness": 4, "appropriateness": 5}}
  ],
  "metrics": {"jaccard": 0.18, "self_bleu": 0.21, "distinct_1": 0.74, "distinct_2": 0.91, "perplexity": 41.2}
}
```

Cada arquivo também traz blocos de proveniência (`provenance` da geração e
`evaluation` da avaliação) com data e versões - veja
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## Reprodutibilidade

Este projeto prioriza reprodutibilidade no nível de *código e versões de
bibliotecas*, e é autodescritivo sobre *quando e como* cada resultado foi
produzido. Ele **não** busca produzir saídas idênticas byte a byte - amostramos
com `temperature = 1.0` e sem *seed* fixa de propósito. Os detalhes, o ambiente
de referência (Python 3.14.5, data de execução) e a justificativa das escolhas
estão em [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## Design Pattern - Ports & Adapters

O código segue o padrão de deisgn **ports & adapters** com dois ports independentes, de modo que é possível trocar *qual modelo responde* e *como ele é instruído* separadamente:

* **`LLMClient`** - *qual modelo responde.* Adaptadores: `echo` (falso, sem
  dependências), `openai` (também atende servidores locais compatíveis via
  `base_url`), `anthropic`, `nvidia` (NVIDIA NIM, compatível com a API da
  OpenAI). Registrados em `scripts/adapters/registry.py`.
* **`PromptingMode`** - *como ele é instruído.* Adaptadores: `direct`,
  `sequence`, `verbalized_sampling`. Registrados em `scripts/modes/registry.py`.

```
scripts/
  domain.py        # tipos imutáveis compartilhados pelos dois ports
  ports.py         # os dois ports: LLMClient + PromptingMode
  prompting.py     # construtores de prompt (pt-BR) puros + parsers (usados pelos modos)
  adapters/        # adaptadores do port de LLM + registro
    echo.py  openai_compat.py  anthropic.py  nvidia.py  registry.py
  modes/           # adaptadores do port de PromptingMode + registro
    direct.py  sequence.py  verbalized_sampling.py  registry.py
  pipeline.py      # raiz de composição: roda um cliente pelos modos escolhidos
  storage.py       # resultados -> results/, entradas + dataset <- data/
  config.py        # carregamento de ambiente + construção de cliente/modo
  __main__.py      # CLI de geração  (python -m scripts)
  metrics/         # implementações das métricas
    lexical.py     #   Jaccard, Self-BLEU, Distinct-N (NLTK)
    fluency.py     #   perplexidade (diretamente via transformers)
    manual.py      #   definições das 4 métricas reportadas por humanos
  evaluation.py    # CLI de métricas automáticas: enriquece os arquivos de resultado
  provenance.py    # grava data da execução + versões de bibliotecas/SDK nos resultados
  ui.py            # app Streamlit para as métricas manuais
data/
  messages.json    # as 32 mensagens de avaliação (8 categorias × 4)
  example.json     # uma entrada de exemplo
results/           # registros gerados (um JSON por mensagem; varreduras vão em run_<ts>/)
```

O núcleo funcional (`prompting`, `pipeline`) depende apenas dos *ports*, nunca de um backend ou modo concreto. Os adaptadores são *factories* / *closures*. O `echo` e o núcleo rodam só com a biblioteca padrão; os SDKs de LLM são *lazy-loaded*, então só o backend que você usa precisa estar instalado. As bibliotecas de métricas são obrigatórias.

### Uso programático

Os dois *ports* são passados de forma independente:

```python
from scripts import build_client, build_modes, run_pipeline, save_result, PipelineInput

client = build_client("echo")                              # troque o LLM aqui
modes = build_modes(["sequence", "verbalized_sampling"])   # troque os modos aqui
result = run_pipeline(client, PipelineInput(message="oi, tudo bem?"), modes)
save_result(result)
```
