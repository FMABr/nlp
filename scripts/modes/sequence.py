"""Sequence mode (baseline B): one prompt asking for all suggestions at once.

Asks the model, in a single call, for ``num_suggestions`` replies returned as a
Python list of strings, then parses that list.
"""

from __future__ import annotations

from ..domain import ArmResult, LLMRequest, PipelineInput, Suggestion, as_generation
from ..ports import LLMClient
from ..prompting import build_sequence_messages, parse_sequence, resolve_system

NAME = "sequence"


def sequence_mode(client: LLMClient, request: PipelineInput) -> ArmResult:
    cfg = request.config
    messages = build_sequence_messages(
        request.message, cfg.num_suggestions, cfg.target_words, resolve_system(request.system)
    )
    response = client(LLMRequest(messages=messages, params=request.params))
    suggestions = tuple(Suggestion(text=t) for t in parse_sequence(response.text))
    return ArmResult(NAME, (as_generation(response),), suggestions)
