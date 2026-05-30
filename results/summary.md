# Resumo da avaliação — Verbalized Sampling

Gerado em 2026-05-30T03:47:12.812575+00:00 a partir de 96 arquivos.

Jaccard e Self-BLEU menores = mais diversidade; Distinct-1/2 maiores = mais diversidade; perplexidade menor = mais fluência. Métricas manuais (1–5) maiores = melhores.

## google/gemma-3n-e4b-it

Mensagens: 32 · runs: run_20260529T140511Z_gemma-3n-e4b-it

| modo | Jaccard | Self-BLEU | Distinct-1 | Distinct-2 | Perplexidade | Util. | Coer. | Fidel. | Adeq. | (avaliadas) |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 0.444 | 0.595 | 0.425 | 0.554 | 480.5 | 3.91 | 4.86 | 4.53 | 3.60 | 160 |
| sequence | 0.081 | 0.073 | 0.793 | 0.946 | 872.2 | 3.81 | 4.73 | 4.36 | 3.77 | 160 |
| verbalized_sampling | 0.095 | 0.054 | 0.753 | 0.950 | 597.3 | 4.05 | 4.86 | 4.56 | 4.03 | 160 |

## meta/llama-3.1-8b-instruct

Mensagens: 32 · runs: run_20260529T150418Z_llama-3.1-8b-instruct

| modo | Jaccard | Self-BLEU | Distinct-1 | Distinct-2 | Perplexidade | Util. | Coer. | Fidel. | Adeq. | (avaliadas) |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 0.087 | 0.047 | 0.758 | 0.958 | 447.4 | 3.21 | 4.09 | 3.94 | 3.44 | 160 |
| sequence | 0.062 | 0.068 | 0.841 | 0.962 | 22320.9 | 3.03 | 4.15 | 3.67 | 3.28 | 160 |
| verbalized_sampling | 0.047 | 0.049 | 0.851 | 0.969 | 1330.6 | 2.93 | 4.05 | 3.43 | 3.25 | 161 |

## nvidia/nemotron-mini-4b-instruct

Mensagens: 32 · runs: run_20260529T145424Z_nemotron-mini-4b-instruct

| modo | Jaccard | Self-BLEU | Distinct-1 | Distinct-2 | Perplexidade | Util. | Coer. | Fidel. | Adeq. | (avaliadas) |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 1.000 | 0.547 | 0.200 | 0.200 | 4057.4 | 3.25 | 4.31 | 3.91 | 3.09 | 160 |
| sequence | 0.042 | 0.037 | 0.921 | 0.986 | 7145.9 | 2.20 | 4.05 | 2.79 | 2.68 | 136 |
| verbalized_sampling | 0.068 | 0.069 | 0.803 | 0.939 | 3412.3 | 2.04 | 3.93 | 2.48 | 2.61 | 135 |
