"""Definitions for the human-reported (manual) metrics.

These are scored per suggestion on a 1-5 scale by a human evaluator through the
Streamlit UI (:mod:`scripts.ui`). This module is the single source of truth for
their keys, labels and scale so the UI and the stored results stay in sync.
"""

from __future__ import annotations

from dataclasses import dataclass

MANUAL_SCALE_MIN = 1
MANUAL_SCALE_MAX = 5


@dataclass(frozen=True)
class ManualMetric:
    """One human-reported metric: its storage key, pt-BR label/help, and the
    slider's initial value in the UI when the metric has not been scored yet."""

    key: str
    label: str
    help: str
    default: int = (MANUAL_SCALE_MIN + MANUAL_SCALE_MAX) // 2


MANUAL_METRICS: tuple[ManualMetric, ...] = (
    ManualMetric(
        "usefulness",
        "Utilidade",
        "Quão útil seria essa sugestão como resposta pronta para enviar?",
    ),
    ManualMetric(
        "coherence",
        "Coerência",
        "A sugestão é internamente coerente e bem formada?",
        # Coerência tende a receber a nota máxima, então parte de 5 por padrão.
        default=MANUAL_SCALE_MAX,
    ),
    ManualMetric(
        "faithfulness",
        "Fidelidade à mensagem original",
        "A sugestão responde de fato ao que a mensagem recebida pede/diz?",
    ),
    ManualMetric(
        "appropriateness",
        "Adequação ao tom solicitado",
        "A sugestão respeita o tom e a formalidade da conversa?",
    ),
)

MANUAL_KEYS: tuple[str, ...] = tuple(m.key for m in MANUAL_METRICS)


def empty_manual_scores() -> dict[str, int | None]:
    """A fresh, unset manual-score record (all metrics ``None``)."""
    return {key: None for key in MANUAL_KEYS}
