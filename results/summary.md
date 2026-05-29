# Resumo da avaliação — Verbalized Sampling

Gerado em 2026-05-29T15:16:44.824545+00:00 a partir de 96 arquivos.

Jaccard e Self-BLEU menores = mais diversidade; Distinct-1/2 maiores = mais diversidade; perplexidade menor = mais fluência. Métricas manuais (1–5) maiores = melhores.

## google/gemma-3n-e4b-it

Mensagens: 32 · runs: run_20260529T140511Z_gemma-3n-e4b-it

| modo | Jaccard | Self-BLEU | Distinct-1 | Distinct-2 | Perplexidade | Util. | Coer. | Fidel. | Adeq. | (avaliadas) |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 0.444 | 0.595 | 0.425 | 0.554 | 480.5 | — | — | — | — | 0 |
| sequence | 0.081 | 0.073 | 0.793 | 0.946 | 872.2 | — | — | — | — | 0 |
| verbalized_sampling | 0.095 | 0.054 | 0.753 | 0.950 | 597.3 | — | — | — | — | 0 |

## meta/llama-3.1-8b-instruct

Mensagens: 32 · runs: run_20260529T150418Z_llama-3.1-8b-instruct

| modo | Jaccard | Self-BLEU | Distinct-1 | Distinct-2 | Perplexidade | Util. | Coer. | Fidel. | Adeq. | (avaliadas) |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 0.087 | 0.047 | 0.758 | 0.958 | 447.4 | — | — | — | — | 0 |
| sequence | 0.062 | 0.068 | 0.841 | 0.962 | 22320.9 | — | — | — | — | 0 |
| verbalized_sampling | 0.047 | 0.049 | 0.851 | 0.969 | 1330.6 | — | — | — | — | 0 |

## nvidia/nemotron-mini-4b-instruct

Mensagens: 32 · runs: run_20260529T145424Z_nemotron-mini-4b-instruct

| modo | Jaccard | Self-BLEU | Distinct-1 | Distinct-2 | Perplexidade | Util. | Coer. | Fidel. | Adeq. | (avaliadas) |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 1.000 | 0.547 | 0.200 | 0.200 | 4057.4 | — | — | — | — | 0 |
| sequence | 0.042 | 0.037 | 0.921 | 0.986 | 7145.9 | — | — | — | — | 0 |
| verbalized_sampling | 0.068 | 0.069 | 0.803 | 0.939 | 3412.3 | — | — | — | — | 0 |
