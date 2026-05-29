"""Lexical automatic metrics, computed with NLTK.

To avoid the risk of a hand-rolled metric skewing results, the actual scoring is
delegated to NLTK's canonical implementations:

* **Jaccard** -- mean pairwise token-set overlap via ``nltk.jaccard_distance``;
* **Self-BLEU** -- ``nltk.translate.bleu_score.sentence_bleu`` (with smoothing),
  each response scored against the others as references (Zhu et al., 2018);
* **Distinct-N** -- unique / total n-grams, n-grams produced by ``nltk.util.ngrams``.

Tokenisation is a simple Unicode word split (lower-cased) so no NLTK corpora
need to be downloaded; the metric maths -- the part worth trusting to a library
-- stays in NLTK.
"""

from __future__ import annotations

import re
from itertools import combinations

from nltk.metrics.distance import jaccard_distance
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.util import ngrams

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lower-case Unicode word tokenisation."""
    return _TOKEN_RE.findall(text.lower())


def jaccard_similarity(texts: list[str]) -> float | None:
    """Mean pairwise Jaccard similarity over token sets.

    Higher => responses share more vocabulary (less lexical diversity). Returns
    ``None`` when fewer than two non-empty responses are available.
    """
    sets = [set(tokenize(t)) for t in texts]
    sets = [s for s in sets if s]
    if len(sets) < 2:
        return None
    sims = [1.0 - jaccard_distance(a, b) for a, b in combinations(sets, 2)]
    return sum(sims) / len(sims)


def distinct_n(texts: list[str], n: int) -> float | None:
    """Distinct-N: ratio of unique n-grams to total n-grams across all responses.

    Higher => more lexical variety. Returns ``None`` when no n-grams exist.
    """
    all_ngrams: list[tuple[str, ...]] = []
    for text in texts:
        all_ngrams.extend(ngrams(tokenize(text), n))
    if not all_ngrams:
        return None
    return len(set(all_ngrams)) / len(all_ngrams)


def self_bleu(texts: list[str]) -> tuple[float | None, list[float | None]]:
    """Self-BLEU: each response scored by BLEU against the others as references.

    Higher => responses repeat one another more (less diversity). Returns
    ``(mean, per_response)`` aligned to ``texts``; entries are ``None`` where a
    score cannot be computed (empty response or no references).
    """
    tokens = [tokenize(t) for t in texts]
    n = len(tokens)
    smooth = SmoothingFunction().method1
    per_response: list[float | None] = []
    for i in range(n):
        references = [tokens[j] for j in range(n) if j != i and tokens[j]]
        if not tokens[i] or not references:
            per_response.append(None)
            continue
        per_response.append(
            sentence_bleu(references, tokens[i], smoothing_function=smooth)
        )
    valid = [p for p in per_response if p is not None]
    mean = sum(valid) / len(valid) if valid else None
    return mean, per_response
