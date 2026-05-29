"""Verbalized Sampling mode: one prompt yielding replies with probabilities.

Asks the model, in a single call, to verbalize a distribution: ``num_suggestions``
replies as JSON, each tagged with its own estimated probability, optionally
constrained below a tuning threshold to push toward more diverse suggestions.
"""

from __future__ import annotations

from ..domain import ArmResult, LLMRequest, PipelineInput, as_generation
from ..ports import LLMClient
from ..prompting import build_vs_messages, parse_vs, resolve_system

NAME = "verbalized_sampling"


def verbalized_sampling_mode(client: LLMClient, request: PipelineInput) -> ArmResult:
    cfg = request.config
    messages = build_vs_messages(
        request.message,
        cfg.num_suggestions,
        cfg.target_words,
        cfg.probability_tuning,
        resolve_system(request.system),
    )
    response = client(LLMRequest(messages=messages, params=request.params))
    suggestions = parse_vs(response.text)
    return ArmResult(NAME, (as_generation(response),), suggestions)
