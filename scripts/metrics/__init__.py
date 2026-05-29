"""Metric implementations.

* :mod:`lexical` -- Jaccard, Self-BLEU, Distinct-N (NLTK).
* :mod:`fluency` -- perplexity (computed directly with ``transformers``).
* :mod:`manual` -- definitions of the human-reported 1-5 metrics.

All metrics are required (not optional): every evaluation run computes the same
set with the same pinned libraries so results stay comparable.
"""

from .fluency import DEFAULT_PERPLEXITY_MODEL, perplexity
from .lexical import distinct_n, jaccard_similarity, self_bleu, tokenize
from .manual import (
    MANUAL_KEYS,
    MANUAL_METRICS,
    MANUAL_SCALE_MAX,
    MANUAL_SCALE_MIN,
    ManualMetric,
    empty_manual_scores,
)

__all__ = [
    "jaccard_similarity",
    "distinct_n",
    "self_bleu",
    "tokenize",
    "perplexity",
    "DEFAULT_PERPLEXITY_MODEL",
    "MANUAL_METRICS",
    "MANUAL_KEYS",
    "MANUAL_SCALE_MIN",
    "MANUAL_SCALE_MAX",
    "ManualMetric",
    "empty_manual_scores",
]
