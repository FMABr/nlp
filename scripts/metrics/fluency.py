"""Fluency metric (perplexity), computed directly with ``transformers``.

Perplexity measures how natural / fluent a response is under a reference
language model: lower is more fluent.

For **reproducibility** the computation is done directly with a pinned
``transformers`` model rather than through ``evaluate.load("perplexity")`` --
the latter downloads its metric script from the HuggingFace Hub at run time
(not pinned by any package version, and network-dependent), which would
undermine reproducibility. The actual maths we delegate to the trusted library:
``transformers`` runs the model forward pass and computes the token-level
cross-entropy loss; we only exponentiate its mean. The single piece of custom
logic -- prepending the model's BOS token so the first content token is also
scored -- mirrors the standard definition.

Each suggestion is short (~15 words) and fits well within the model's context
window, so a single forward pass per response is exact; no sliding window is
needed.

This is a required dependency, not an optional one: every evaluation run
computes perplexity with the same pinned model so results are comparable.
"""

from __future__ import annotations

from functools import lru_cache

# A small Portuguese GPT-2; appropriate since the responses are in pt-BR. The
# model id is recorded in each result's provenance so the reference model used
# is always documented. Override via the evaluation CLI / API only deliberately.
DEFAULT_PERPLEXITY_MODEL = "pierreguillou/gpt2-small-portuguese"


@lru_cache(maxsize=4)
def _load_model(model_id: str, device: str):
    """Load and cache the (tokenizer, model) for ``model_id`` on ``device``.

    Cached per process so a run that scores many files loads the reference model
    only once. Returns the model in ``eval`` mode on the chosen device.
    """
    import torch  # noqa: F401  (ensures torch is importable before transformers)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).eval().to(device)
    return tokenizer, model


def perplexity(
    texts: list[str],
    model_id: str = DEFAULT_PERPLEXITY_MODEL,
    *,
    device: str | None = None,
) -> tuple[float | None, list[float | None]]:
    """Per-response perplexity under ``model_id`` plus the mean.

    Returns ``(mean, per_response)`` aligned to ``texts``; entries are ``None``
    for responses that are empty or too short to score (fewer than two tokens).
    The reference model is loaded once per process and cached across calls.
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = _load_model(model_id, device)

    bos_id = tokenizer.bos_token_id
    per_response: list[float | None] = []
    for text in texts:
        if not text.strip():
            per_response.append(None)
            continue
        input_ids = tokenizer(text, return_tensors="pt").input_ids
        if bos_id is not None:
            start = torch.tensor([[bos_id]], dtype=input_ids.dtype)
            input_ids = torch.cat([start, input_ids], dim=1)
        if input_ids.size(1) < 2:
            per_response.append(None)
            continue
        input_ids = input_ids.to(device)
        with torch.no_grad():
            loss = model(input_ids, labels=input_ids).loss
        per_response.append(float(torch.exp(loss)))

    valid = [p for p in per_response if p is not None]
    mean = sum(valid) / len(valid) if valid else None
    return mean, per_response
