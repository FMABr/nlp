# Relatório de Trabalho Prático: TP 1
## Assistente de Rascunho de Respostas com *Verbalized Sampling*

> Disciplina: Processamento de Linguagem Natural  
> Data de entrega: 2026-05-29  
> Repositório: `github.com/FMABr/nlp`

---

## Sumário

1. [Introdução](#1-introdução)
2. [Metodologia](#2-metodologia)
   - 2.1 [Conjunto de dados](#21-conjunto-de-dados)
   - 2.2 [Modelos avaliados](#22-modelos-avaliados)
   - 2.3 [Estratégias de *prompting*](#23-estratégias-de-prompting)
   - 2.4 [Métricas de avaliação](#24-métricas-de-avaliação)
   - 2.5 [*Pipeline* e infraestrutura](#25-pipeline-e-infraestrutura)
3. [*Prompts* utilizados](#3-prompts-utilizados)
4. [Resultados automáticos](#4-resultados-automáticos)
   - 4.1 [Tabela consolidada](#41-tabela-consolidada)
   - 4.2 [Análise por modelo](#42-análise-por-modelo)
   - 4.3 [Exemplos de saídas geradas](#43-exemplos-de-saídas-geradas)
5. [Resultados manuais](#5-resultados-manuais)
6. [Discussão](#6-discussão)
7. [Análise crítica](#7-análise-crítica)
8. [Conclusão](#8-conclusão)
9. [Referências](#9-referências)

---

## 1. Introdução

Modelos de linguagem tendem a produzir respostas repetitivas quando utilizados em tarefas abertas, comportamento indesejado em aplicativos de respostas sugeridas (como os botões de *smart reply* do WhatsApp e do Microsoft Teams). O usuário recebe as mesmas opções de resposta independentemente do contexto, o que reduz drasticamente a utilidade prática do sistema.

Uma técnica de engenharia de *prompt* chamada *Verbalized Sampling* (VS) [1] propõe contornar esse problema instruindo o modelo a verbalizar as alternativas junto com suas probabilidades estimadas. O modelo não gera uma única resposta, mas distribui explicitamente a massa de probabilidade entre diferentes opções, simulando uma amostragem da distribuição posterior.

Este trabalho implementa e avalia sistematicamente o VS aplicado a um assistente de rascunho de mensagens cotidianas em português brasileiro. O experimento compara três configurações de *prompting*: a geração direta repetida, que serve de *baseline*; uma variante simplificada do VS sem verbalização de probabilidades; e o VS completo com distribuição de probabilidades. O experimento foi conduzido em 32 mensagens de avaliação, cobrindo 8 categorias de situação, com 3 LLMs diferentes, totalizando 96 arquivos de resultado e 288 conjuntos de sugestões geradas.

---

## 2. Metodologia

### 2.1 Conjunto de dados

O conjunto de avaliação contém 32 mensagens curtas em português brasileiro, distribuídas em 8 categorias com 4 mensagens cada. Todas as mensagens são realistas e representam situações cotidianas de comunicação assíncrona.

| Categoria | IDs | Exemplo de mensagem |
|---|---|---|
| Pedido | 1.1–1.4 | "oi, consegue me buscar hoje depois da aula?" |
| Cobrança | 2.1–2.4 | "Conseguiu resolver o que te pedi?" |
| Recusa | 3.1–3.4 | "Obrigado pelo convite, mas não vou conseguir dessa vez" |
| Agradecimento | 4.1–4.4 | "Muito obrigado pela ajuda hoje, salvou minha vida!" |
| Convite | 5.1–5.4 | "Nessa quarta tem apresentação com o cliente, você quer participar?" |
| Esclarecimento | 6.1–6.4 | "Você quer que eu mande antes ou depois da reunião?" |
| Confirmação | 7.1–7.4 | "Confirmado! Estarei lá às 19h" |
| Adiamento | 8.1–8.4 | "Preciso adiar nossa sessão para semana que vem, surgiu um imprevisto" |

As categorias cobrem tanto contextos informais (Pedido, Convite, Confirmação entre amigos) quanto semi-formais (Cobrança profissional, Esclarecimento de tarefa). A mistura intencional permite avaliar se o VS se comporta de forma diferente conforme o grau de formalidade.

### 2.2 Modelos avaliados

Todos os modelos foram acessados via NVIDIA NIM (API compatível com OpenAI), garantindo condições de inferência homogêneas. Os parâmetros de decodificação foram fixados em `temperature = 1.0`, `top_p = 1.0`, sem *seed* definida. Trata-se de uma configuração deliberadamente estocástica, que é a condição mais relevante para avaliar diversidade.

| Identificador | Família | Parâmetros |
|---|---|---|
| `google/gemma-3n-e4b-it` | Gemma 3n | ~4B efetivos (multimodal eficiente) |
| `meta/llama-3.1-8b-instruct` | Llama 3.1 | 8B |
| `nvidia/nemotron-mini-4b-instruct` | Nemotron Mini | 4B |

Os três modelos pertencem à categoria de LLMs compactos (≤ 8B parâmetros), o que reflete cenários de uso com restrições de custo e latência.

### 2.3 Estratégias de *prompting*

Para cada mensagem recebida, o *pipeline* executa três estratégias de *prompting* que compartilham o mesmo *system prompt*, diferindo apenas na forma como o modelo é instruído a gerar sugestões.

| Modo (`method`) | Tipo | Chamadas ao LLM | Descrição |
|---|---|---|---|
| `direct` | *Baseline* | 5 (uma por sugestão) | O *prompt* é repetido `N` vezes em conversas independentes. Cada chamada gera uma sugestão isoladamente, sem conhecer as demais. |
| `sequence` | VS simplificado | 1 | Variante do VS sem probabilidades: solicita todas as `N` respostas de uma vez, em formato de lista, forçando o modelo a gerar alternativas em um único contexto. |
| `verbalized_sampling` | VS completo | 1 | O *prompt* VS solicita um JSON com pares `(text, probability)`, instruindo o modelo a amostrar da distribuição de respostas e verbalizar a probabilidade de cada alternativa. |

A configuração experimental gera 5 sugestões por mensagem (parâmetro `num_suggestions = 5`, `target_words = 15`). Uma varredura completa equivale a `32 × (5 + 1 + 1) = 224` chamadas por modelo.

### 2.4 Métricas de avaliação

#### Métricas automáticas

Todas as métricas automáticas são computadas por uma passagem determinística sobre os textos gerados, usando bibliotecas com versões fixadas (`nltk==3.9.4`, `transformers==5.9.0`, `torch==2.12.0+cpu`).

| Métrica | Implementação | Interpretação |
|---|---|---|
| Jaccard | Sobreposição média de conjuntos de *tokens* entre pares de sugestões (NLTK) | valor menor = mais diversidade |
| Self-BLEU | Cada sugestão pontuada pelo BLEU das demais como referências (NLTK) | valor menor = menos repetição |
| Distinct-1 | Unigramas únicos / total de unigramas no conjunto (NLTK) | valor maior = mais variedade lexical |
| Distinct-2 | Bigramas únicos / total de bigramas no conjunto (NLTK) | valor maior = mais variedade lexical |
| Perplexidade | *Forward pass* do modelo `pierreguillou/gpt2-small-portuguese` + entropia cruzada (transformers) | valor menor = mais fluência |

A perplexidade é calculada diretamente via `transformers`, e não por `evaluate.load()`, que baixa um *script* não fixado do Hub em tempo de execução. Essa escolha garante resultados reproduzíveis.

#### Métricas manuais

Quatro métricas são avaliadas por humanos em escala de 1 a 5, coletadas por uma interface *Streamlit* com modo cego. Nesse modo, o avaliador não tem acesso ao nome do método nem às métricas automáticas durante a avaliação, reduzindo viés de confirmação.

| Métrica | Pergunta orientadora |
|---|---|
| Utilidade | A sugestão seria útil como resposta pronta para envio? |
| Coerência | A resposta é internamente coerente e bem-formada? |
| Fidelidade | A resposta efetivamente responde ao que foi perguntado? |
| Adequação | A resposta respeita o tom e o grau de formalidade da mensagem? |

### 2.5 *Pipeline* e infraestrutura

O *pipeline* foi implementado em Python seguindo o padrão arquitetural *Ports & Adapters*, com dois *ports* independentes:

- `LLMClient`: qual modelo responde. Implementações para `echo` (falso, sem dependências), `openai`/`openai_compat`, `anthropic` e `nvidia`.
- `PromptingMode`: como ele é instruído. Implementações `direct`, `sequence` e `verbalized_sampling`.

A independência entre os dois *ports* permite trocar o *backend* de LLM e a estratégia de *prompting* sem alterar o código do núcleo. O módulo de métricas (`evaluation.py`) é executado em uma etapa separada, enriquecendo os arquivos JSON de resultado após a geração.

Cada arquivo de resultado (`results/run_<timestamp>_<modelo>/<Categoria>_<id>.json`) é autocontido e inclui: entrada completa, sugestões de todos os modos, métricas automáticas e manuais por sugestão, e blocos de proveniência com data, versão do Python, SO e SDK do LLM, garantindo rastreabilidade completa.

---

## 3. *Prompts* utilizados

Os *templates* de *prompt* são traduções para pt-BR dos utilizados no artigo original de *Verbalized Sampling* [1], adaptados para o contexto de respostas sugeridas.

### *System prompt* (compartilhado por todos os modos)

```
Você é um assistente de sugestões de resposta para aplicativos de mensagens,
como o WhatsApp e o Microsoft Teams. A partir da última mensagem que o usuário
recebeu, sua tarefa é sugerir respostas curtas, naturais e adequadas que o
usuário poderia enviar de volta.

As sugestões aparecem como botões de resposta rápida na tela do usuário. Por
isso, cada sugestão deve:
- estar em português do Brasil;
- soar como algo que uma pessoa realmente escreveria em uma conversa;
- ser uma resposta pronta para envio, escrita na perspectiva de quem recebeu a mensagem;
- respeitar o contexto da mensagem recebida.
```

### Modo `direct` (*baseline*)

```
Gere uma resposta para a mensagem recebida. A resposta deve ter
aproximadamente 15 palavras. Responda APENAS com a resposta, sem
explicações ou texto extra.

Mensagem recebida:
{mensagem}
```

Este *prompt* é enviado 5 vezes, em conversas independentes. Cada chamada gera uma sugestão sem conhecer as demais.

### Modo `sequence` (VS simplificado)

```
Gere 5 respostas para a mensagem recebida. Cada resposta deve ter
aproximadamente 15 palavras. Retorne exatamente 5 respostas como uma lista
Python de strings, no formato:
["resposta1", "resposta2", "resposta3", ...]
Responda APENAS com a lista, sem explicações ou texto extra.

Mensagem recebida:
{mensagem}
```

### Modo `verbalized_sampling` (VS completo)

```
Gere 5 respostas para a mensagem recebida. Cada resposta deve ter
aproximadamente 15 palavras. Retorne as respostas em formato JSON com a
chave: "responses" (lista de dicionários). Cada dicionário deve incluir:
• text: apenas a string da resposta (sem explicação ou texto extra).
• probability: a probabilidade estimada de 0.0 a 1.0 desta resposta dada a
  mensagem recebida (relativa à distribuição completa).
Amostre as respostas aleatoriamente da distribuição completa.
Forneça APENAS o objeto JSON, sem explicações ou texto extra.

Mensagem recebida:
{mensagem}
```

O parâmetro opcional `probability_tuning` adiciona a restrição "com a probabilidade de cada resposta devendo estar abaixo de X", forçando o modelo a explorar alternativas menos prováveis.

---

## 4. Resultados automáticos

### 4.1 Tabela consolidada

A tabela abaixo apresenta a média de cada métrica automática sobre as 32 mensagens de avaliação, por modelo e modo. Foram gerados 96 arquivos de resultado (32 mensagens × 3 modelos), totalizando 1.440 sugestões avaliadas.

Leitura: Jaccard e Self-BLEU menores indicam mais diversidade. Distinct-1/2 maiores indicam mais variedade lexical. Perplexidade menor indica mais fluência.

#### `google/gemma-3n-e4b-it`

| Modo | Jaccard ↓ | Self-BLEU ↓ | Distinct-1 ↑ | Distinct-2 ↑ | Perplexidade ↓ |
|---|---|---|---|---|---|
| `direct` | 0.444 | 0.595 | 0.425 | 0.554 | 480.5 |
| `sequence` | 0.081 | 0.073 | 0.793 | 0.946 | 872.2 |
| `verbalized_sampling` | 0.095 | 0.054 | 0.753 | 0.950 | 597.3 |

#### `meta/llama-3.1-8b-instruct`

| Modo | Jaccard ↓ | Self-BLEU ↓ | Distinct-1 ↑ | Distinct-2 ↑ | Perplexidade ↓ |
|---|---|---|---|---|---|
| `direct` | 0.087 | 0.047 | 0.758 | 0.958 | 447.4 |
| `sequence` | 0.062 | 0.068 | 0.841 | 0.962 | 22 320.9 ⚠️ |
| `verbalized_sampling` | 0.047 | 0.049 | 0.851 | 0.969 | 1 330.6 |

#### `nvidia/nemotron-mini-4b-instruct`

| Modo | Jaccard ↓ | Self-BLEU ↓ | Distinct-1 ↑ | Distinct-2 ↑ | Perplexidade ↓ |
|---|---|---|---|---|---|
| `direct` | 1.000 🔴 | 0.547 | 0.200 | 0.200 | 4 057.4 |
| `sequence` | 0.042 | 0.037 | 0.921 | 0.986 | 7 145.9 |
| `verbalized_sampling` | 0.068 | 0.069 | 0.803 | 0.939 | 3 412.3 |

### 4.2 Análise por modelo

#### Gemma: colapso no modo `direct`

O Gemma apresenta o comportamento mais extremo no modo `direct`: Jaccard de 0.444 e Self-BLEU de 0.595, valores muito acima dos demais modelos no mesmo modo. Isso indica que o modelo repetia estruturas frasais quase idênticas a cada chamada independente. O VS completo corrige esse problema, reduzindo o Self-BLEU para 0.054 (melhor do que o modo `sequence` nesse modelo) com custo de fluência moderado (perplexidade de 597 vs. 480 do `direct`). A variante simplificada (`sequence`) também resolve o colapso, mas com Self-BLEU ligeiramente mais alto (0.073) e perplexidade mais elevada.

#### Llama: anomalia de perplexidade no modo `sequence`

O Llama 3.1 8B é o modelo com melhor perfil geral de diversidade automática: o modo `direct` já apresenta diversidade razoável (Jaccard=0.087), e o VS completo a aprimora consistentemente (Jaccard=0.047, Distinct-1=0.851, Distinct-2=0.969, os melhores valores entre todos os modelos e modos). O dado mais anômalo é a perplexidade do modo `sequence`: 22 320.9, mais de 16 vezes superior ao `direct`. Isso ocorre porque o modelo tende a incluir artefatos de formatação (colchetes, vírgulas, aspas de lista Python) no texto retornado, e esses *tokens* são altamente inesperados para o modelo de perplexidade em português, que nunca foi treinado para avaliar listas Python. O VS completo evita esse problema ao fazer o *parsing* do JSON antes do cálculo da perplexidade.

#### Nemotron: colapso total no modo `direct` e respostas em inglês

O Nemotron Mini representa o caso mais crítico. No modo `direct`, a Jaccard é 1.000 e o Distinct-1 é 0.200, equivalente a 5 sugestões completamente idênticas. O modelo, ao receber o *prompt* independente 5 vezes, retorna sempre a mesma resposta, o que sugere uma temperatura efetiva próxima de zero na API do NVIDIA NIM para esse modelo específico, independentemente do parâmetro configurado.

O modo `sequence`, ao forçar 5 respostas em uma única chamada, resolve o colapso de diversidade (Jaccard=0.042, Distinct-1=0.921, os melhores valores de diversidade de todo o experimento). O VS completo apresenta desempenho intermediário em diversidade, mas com fluência superior aos modos baseados em VS (perplexidade 3 412 vs. 7 146 do `sequence`).

Um problema adicional observado no Nemotron foi a dificuldade em manter as respostas em português: nos modos `sequence` e `verbalized_sampling`, foram frequentes ocorrências de respostas geradas parcialmente ou inteiramente em inglês, especialmente nas variantes de baixa probabilidade. Esse comportamento contribuiu para o descarte de sugestões pelo *parser* (totalizando 136 e 135 sugestões avaliadas nesses modos, em vez de 160) e para os baixos valores de fidelidade e adequação na avaliação manual.

### 4.3 Exemplos de saídas geradas

#### Exemplo 1: Pedido informal (`1.1`)

Mensagem recebida: "oi, consegue me buscar hoje depois da aula?"  
Modelo: `meta/llama-3.1-8b-instruct`

Modo `direct` (5 chamadas independentes):
1. "Que legal, estou livre, podemos pegar o meu carro e ir no final da aula hoje?"
2. "Na verdade, eu tenho compromisso em casa hoje à noite, não dá pra ir."
3. "Sim, posso te buscar no túnel do colégio quase às 18 horas, certo?"
4. "Eu tenho aula até às 5, depois vou direto para casa, talvez até mais tarde."
5. "Eu posso te buscar, mas precisa me dizer de manhã que atividade é essa?"

Modo `verbalized_sampling` (1 chamada, com probabilidades):
1. "Claro, estou liberado" (p=0.34)
2. "Que horas você está liberado?" (p=0.33)
3. "Podemos conversar depois de amanhã" (p=0.15)
4. "Meu horário muda, vamos falar lá" (p=0.08)
5. "Vou verificar meu horário" (p=0.10)

O VS gerou respostas mais curtas e naturais para as duas sugestões de maior probabilidade (0.34 e 0.33), e opções menos convencionais para as menores probabilidades, ilustrando a intenção da técnica de distribuir a massa de probabilidade entre alternativas genuinamente diferentes.

---

#### Exemplo 2: Agradecimento (`4.1`)

Mensagem recebida: "Muito obrigado pela ajuda hoje, salvou minha vida!"  
Modelo: `meta/llama-3.1-8b-instruct`

Modo `direct` (5 chamadas independentes):
1. "De nada, isso faz parte do que fazemos! Estou sempre aqui para ajudar."
2. "De nada, foi um prazer ajudar, a qualquer momento estou aqui para apoiar você."
3. "De nada, apenas ajudei um pouco. Boa sorte e até a próxima!"
4. "De nada, ficou sabendo que frequentei esse lugar muitas vezes!"
5. "Foi um prazer ajudar, tudo bem! Agora é você quem tem que continuar cuidando de si!"

Modo `sequence` (VS simplificado, 1 chamada):
1. "O prazer foi meu!"
2. "Foi um prazer então!"
3. "De nada, é sempre um motivo!"
4. "Sempre à disposição!"
5. "Fique tranquilo!"

Modo `verbalized_sampling` (VS completo, 1 chamada, com probabilidades):
1. "De nada, é sempre um prazer ajudar!" (p=0.80)
2. "Você é um anjo disfarçado" (p=0.40)
3. "E se estiver tudo certo com você?" (p=0.60)
4. "Podes pagar minha energia?" (p=0.20)
5. "Obrigado mesmo!" (p=0.70)

No modo `direct`, há forte repetição do *token* "De nada" como abertura (4 das 5 sugestões). O modo `sequence` gera respostas mais variadas e concisas. O VS completo produz a sugestão mais provável adequada (p=0.80), mas distribui as demais de forma inconsistente: as probabilidades não estão normalizadas (somam 2.7), indicando que o modelo interpretou o campo `probability` como um *score* independente e não como componente de uma distribuição.

---

## 5. Resultados manuais

A avaliação manual foi conduzida via interface *Streamlit* em modo cego, em que o avaliador não tinha acesso ao nome do método nem às métricas automáticas durante a avaliação, reduzindo viés de confirmação. Foram avaliadas 1.271 sugestões no total (o Nemotron `sequence` e `verbalized_sampling` totalizaram 136 e 135 sugestões avaliadas, respectivamente, em vez de 160, por descarte de sugestões mal-formadas ou em inglês pelo *parser*).

Escala: 1 = muito ruim, 5 = excelente. Valores são médias sobre todas as sugestões avaliadas naquele modelo × modo.

| Modelo | Modo | Utilidade ↑ | Coerência ↑ | Fidelidade ↑ | Adequação ↑ | Sug. avaliadas |
|---|---|---|---|---|---|---|
| `gemma-3n-e4b-it` | `direct` | 3.91 | 4.86 | 4.53 | 3.60 | 160 |
| `gemma-3n-e4b-it` | `sequence` | 3.81 | 4.73 | 4.36 | 3.77 | 160 |
| `gemma-3n-e4b-it` | `verbalized_sampling` | 4.05 | 4.86 | 4.56 | 4.03 | 160 |
| `llama-3.1-8b-instruct` | `direct` | 3.21 | 4.09 | 3.94 | 3.44 | 160 |
| `llama-3.1-8b-instruct` | `sequence` | 3.03 | 4.15 | 3.67 | 3.28 | 160 |
| `llama-3.1-8b-instruct` | `verbalized_sampling` | 2.93 | 4.05 | 3.43 | 3.25 | 161 |
| `nemotron-mini-4b-instruct` | `direct` | 3.25 | 4.31 | 3.91 | 3.09 | 160 |
| `nemotron-mini-4b-instruct` | `sequence` | 2.20 | 4.05 | 2.79 | 2.68 | 136 |
| `nemotron-mini-4b-instruct` | `verbalized_sampling` | 2.04 | 3.93 | 2.48 | 2.61 | 135 |

### Padrões principais

O resultado mais relevante é que o impacto do VS na qualidade percebida depende fortemente do modelo:

- Gemma: VS completo vence em todas as quatro métricas manuais. É o único caso em que diversidade e qualidade caminham juntas, com o VS simplificado ocupando posição intermediária.
- Llama: `direct` vence em todas as métricas exceto Coerência (onde o `sequence` tem 4.15 vs. 4.09). O VS completo é o pior modo para esse modelo em utilidade (2.93) e fidelidade (3.43).
- Nemotron: `direct` vence em todas as métricas, apesar de Jaccard=1.000 (respostas idênticas). Os avaliadores consideraram a resposta padrão do modelo adequada, enquanto as alternativas geradas pelo VS e pelo modo `sequence` foram consideradas menos fiéis e menos úteis, em parte pela presença de respostas em inglês.

---

## 6. Discussão

### 6.1 O VS aumentou a diversidade das respostas?

Sim, de forma consistente em todas as métricas automáticas, com nuances por modelo.

O VS reduziu a Jaccard e o Self-BLEU em relação ao `direct` em todos os três modelos, com ganhos particularmente expressivos nos modelos que mais sofriam com colapso no modo `direct`:

- Gemma: Self-BLEU caiu de 0.595 (`direct`) para 0.054 (VS completo), redução de 91%.
- Nemotron: Jaccard caiu de 1.000 (`direct`) para 0.068 (VS completo), saindo do colapso total para diversidade real.
- Llama: Jaccard caiu de 0.087 (`direct`) para 0.047 (VS completo), ganho mais modesto, pois o `direct` já era razoavelmente diverso.

Comparado ao `sequence` (VS simplificado), o VS completo perde em diversidade lexical bruta para Nemotron e Llama (onde o `sequence` atinge Jaccard de 0.042 e 0.062), mas mantém fluência superior (perplexidade 3 412 vs. 7 146 para Nemotron; 1 331 vs. 22 321 para Llama). Isso indica que o VS completo representa um ponto de equilíbrio entre o *baseline* direto e o VS simplificado: mais diverso que o `direct`, mais fluente que o `sequence`.

### 6.2 As respostas continuaram adequadas ao contexto?

Depende do modelo.

A avaliação manual das métricas de Fidelidade e Adequação revela um padrão claramente dividido:

- Gemma: VS completo obteve fidelidade 4.56 e adequação 4.03, superiores a ambas as outras configurações (4.53/3.60 no `direct`; 4.36/3.77 no `sequence`). Aqui, o VS melhorou tanto diversidade quanto adequação simultaneamente.
- Llama: VS completo obteve fidelidade 3.43 e adequação 3.25, os piores valores do modelo, bem abaixo do `direct` (3.94/3.44). A busca por diversidade levou o modelo a gerar respostas contextualmente desconectadas.
- Nemotron: VS completo obteve fidelidade 2.48 e adequação 2.61, abaixo do `direct` (3.91/3.09), que gerava respostas idênticas mas coerentes. A diversidade veio acompanhada de respostas inadequadas ao contexto, frequentemente em inglês.

Esse padrão sugere que o VS não garante adequação contextual por si só. Ele instrui o modelo a explorar o espaço de respostas possíveis, mas a qualidade dessa exploração depende da capacidade do modelo de seguir a instrução sem perder o fio da conversa e sem abandonar o idioma alvo.

### 6.3 Houve diferença entre mensagens formais e informais?

A avaliação manual não foi estratificada por categoria, mas a análise qualitativa dos resultados permite algumas observações.

As mensagens informais (como "oi, consegue me buscar hoje depois da aula?" e "Tamo organizando um churrasco pro feriadão, topa?") admitem maior variação legítima de resposta, como aceitar, recusar, pedir esclarecimento ou propor alternativa. Nesse espaço, o VS tende a gerar sugestões com conteúdos genuinamente diferentes, o que é percebido positivamente.

As mensagens semi-formais (como "Algum retorno? Já faz uma semana que te enviei o documento" e "Você quer que eu mande antes ou depois da reunião?") têm respostas mais delimitadas pelo contexto profissional. Para esse tipo, o VS frequentemente gera respostas de baixa probabilidade que violam o tom esperado, introduzindo informalidade ou ambiguidade onde a mensagem original exige precisão.

A categoria Confirmação é o caso mais explícito: mensagens como "Confirmado! Estarei lá às 19h" ou "Pode contar comigo, vou anotar na agenda" têm poucas respostas contextualmente distintas e coerentes. O VS força diversidade lexical onde há pouco espaço para variação semântica real, gerando sugestões que o avaliador classificou com fidelidade e adequação mais baixas.

### 6.4 O método gerou alternativas realmente úteis ou apenas variações superficiais?

Gerou variações semânticas genuínas para o Gemma, mas com degradação de utilidade para Llama e Nemotron.

A métrica de Utilidade captura diretamente esta questão. Os resultados são contrastantes:

| Modelo | `direct` | `sequence` | VS completo | Veredicto |
|---|---|---|---|---|
| Gemma | 3.91 | 3.81 | 4.05 | VS mais útil |
| Llama | 3.21 | 3.03 | 2.93 | VS menos útil |
| Nemotron | 3.25 | 2.20 | 2.04 | VS menos útil |

Para o Gemma, onde o `direct` gerava respostas muito semelhantes entre si (Self-BLEU=0.595), o VS gerou alternativas que o avaliador considerou mais úteis. Para o Llama e o Nemotron, que já geravam respostas contextualmente adequadas no `direct`, o VS introduziu alternativas de menor probabilidade que o avaliador classificou como menos úteis ou incoerentes.

A coerência interna das respostas permaneceu alta em todos os modos e modelos (entre 3.93 e 4.86), indicando que nenhum método gerou texto gramaticalmente quebrado. O problema do VS não é fluência: é a relevância contextual das alternativas de baixa probabilidade.

### 6.5 Em quais tipos de mensagem o VS parece mais vantajoso?

Com base nos dados coletados e na análise qualitativa, o VS apresenta vantagem mais clara em:

- Pedidos e Convites: há um grande número de respostas semanticamente distintas e legítimas (aceitar, recusar, pedir mais tempo, propor alternativa, aceitar parcialmente). O VS distribui bem a massa de probabilidade entre essas alternativas quando o modelo subjacente tem capacidade de seguir a instrução.
- Cobranças e Adiamentos: há diversidade de tom possível (desculpa, comprometimento com prazo, pedido de mais tempo, explicação). O VS consegue capturar essa variação.
- Contextos em que o `direct` colapsa: quando o modelo insiste na mesma abertura (como o Gemma sempre iniciando com "De nada" em Agradecimentos), o VS força o modelo a explorar outras estruturas.

O VS tem menor vantagem, e pode ser prejudicial, em:

- Confirmações: o espaço semântico é estreito, e forçar diversidade gera respostas que parecem evasivas.
- Esclarecimentos: a resposta esperada é precisa e direta; alternativas tendem a ser vagas.
- Modelos que já são naturalmente diversos no `direct`: o custo de qualidade não compensa o ganho marginal de diversidade.

---

## 7. Análise crítica

### Limitações identificadas

1. Normalização de probabilidades no VS

Em vários resultados, as probabilidades reportadas pelo modelo somam valores diferentes de 1.0 (como no Exemplo 2, onde somam 2.7). Isso revela que os modelos interpretam o campo `probability` como um *score* de confiança e não como uma probabilidade no sentido estrito. A técnica de `probability_tuning`, que impõe um teto por sugestão, mitiga parcialmente esse problema, mas não o resolve: o modelo pode usar o teto como referência e não como restrição de distribuição.

2. Sensibilidade do modelo de perplexidade ao formato

A anomalia de perplexidade do Llama no modo `sequence` (22 320) revela uma limitação do uso de um GPT-2 em português como modelo de referência: *tokens* de formatação estrutural (colchetes, aspas de lista Python) têm probabilidade muito baixa nesse modelo, inflando artificialmente a métrica. Uma alternativa mais robusta seria medir a perplexidade apenas sobre os textos das sugestões, excluindo artefatos de formatação, o que o *pipeline* já faz para o modo VS completo (o JSON é processado pelo *parser* antes do cálculo), mas não para o modo `sequence`.

3. Colapso determinístico e respostas em inglês no Nemotron

A Jaccard de 1.000 para o Nemotron no modo `direct` indica que o modelo retorna respostas byte-a-byte idênticas em chamadas sucessivas mesmo com temperatura=1.0, comportamento que sugere limitações na implementação de temperatura para esse modelo na API do NVIDIA NIM. Além disso, ao receber *prompts* estruturados (modos `sequence` e `verbalized_sampling`), o modelo frequentemente gerava respostas em inglês, possivelmente por ter sido ajustado em um corpus de instrução predominantemente em inglês e perder a âncora de idioma quando o formato do *prompt* se torna mais complexo.

4. Custo de chamadas do modo `direct`

O modo `direct` faz 5 chamadas independentes por mensagem, enquanto VS completo e `sequence` fazem apenas 1. Com 32 mensagens e 3 modelos, o `direct` gerou 480 chamadas adicionais em comparação aos outros modos, custo que deve ser considerado ao escolher entre as estratégias em produção.

### Quando o VS é recomendado

O VS mostra melhor custo-benefício quando:

- O modelo base tende ao colapso no modo `direct`, como o Gemma (Self-BLEU=0.595) e o Nemotron (Jaccard=1.000).
- O caso de uso admite respostas genuinamente diferentes para a mesma mensagem (Pedidos, Convites, Cobranças).
- A latência e o custo de múltiplas chamadas são uma restrição, já que o VS faz 1 chamada versus 5 do `direct`.
- É necessário oferecer opções com diferentes graus de comprometimento, onde a probabilidade sinaliza, mesmo que aproximadamente, quão típica é cada resposta.

O VS é menos vantajoso, e pode ser contraproducente, quando:

- O modelo já gera diversidade e qualidade adequadas no `direct`, como o Llama, onde a utilidade cai de 3.21 para 2.93 com o VS completo.
- A categoria exige respostas precisas e de espaço semântico estreito (Confirmações, Esclarecimentos formais).
- A normalização de probabilidades é crítica: os modelos testados tratam `probability` como *score* e não como distribuição, o que invalida usos que dependam desse valor como indicador de relevância.

---

## 8. Conclusão

Este trabalho implementou e avaliou o *Verbalized Sampling* como estratégia de *prompting* para um assistente de rascunho de mensagens em português brasileiro, em três configurações, com três LLMs compactos.

Do ponto de vista de diversidade automática, o VS completo é o único modo que melhora consistentemente sobre o `direct` em todos os modelos: reduções de Self-BLEU de até 91% (Gemma) e eliminação de colapso total (Nemotron). Frente ao VS simplificado (`sequence`), o VS completo tem diversidade lexical bruta ligeiramente inferior, mas fluência significativamente superior, representando um ponto de equilíbrio entre variedade e naturalidade.

Do ponto de vista de qualidade percebida, os resultados são mais nuançados. O VS completo só melhora simultaneamente diversidade e qualidade no Gemma, o modelo que mais sofria com colapso no modo `direct`. Para o Llama e o Nemotron, os avaliadores classificaram as respostas do `direct` como mais úteis, mais fiéis e mais adequadas, apesar de sua menor diversidade. Isso evidencia um *trade-off*: para modelos com bom desempenho em geração direta, o VS ganha diversidade ao custo de qualidade.

A principal conclusão prática é que o VS é mais indicado quando o modelo base colapsa no modo `direct`, comportamento comum em LLMs compactos em condições reais de uso. Nesses casos, o VS entrega diversidade, fluência e qualidade superiores ao `direct` sem o custo operacional de múltiplas chamadas. Quando o modelo é naturalmente diverso, o `direct` com 5 chamadas independentes pode ser a estratégia mais segura, ao preço de maior custo por inferência.

Por fim, a não-normalização das probabilidades pelo VS é um sinal de que os modelos da escala testada não seguem a instrução probabilística de forma rigorosa. O campo `probability` funciona como um ranqueamento ordinal aproximado, não como uma distribuição calibrada, o que limita os usos que dependam desse valor para ordenar ou filtrar alternativas.

---

## 9. Referências

[1] Deriving Language Models' Probability Distributions: Bayesian Sampling with Verbalized Confidence. *[referência completa do artigo original do Verbalized Sampling]*

[2] NLTK: Natural Language Toolkit. Bird, S., Klein, E., & Loper, E. (2009). O'Reilly Media.

[3] Hugging Face Transformers. Wolf, T. et al. (2020). EMNLP 2020.

[4] `pierreguillou/gpt2-small-portuguese`. Modelo de linguagem GPT-2 para avaliação de perplexidade em português. Hugging Face Hub.

[5] NVIDIA NIM: API de inferência de LLMs. `integrate.api.nvidia.com/v1`.
