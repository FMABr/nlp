"""Direct mode (baseline A): the Direct prompt repeated as separate conversations.

Asks the model for a *single* reply, then repeats the whole prompt
``num_suggestions`` times -- each call an independent conversation -- and
accumulates the single replies into the suggestion set. This is the most
faithful "no technique" baseline: every suggestion is sampled from a fresh,
unconditioned generation.
"""

from __future__ import annotations

from ..domain import ArmResult, LLMRequest, PipelineInput, Suggestion, as_generation
from ..ports import LLMClient
from ..prompting import build_direct_messages, parse_direct, resolve_system

NAME = "direct"


def direct_mode(client: LLMClient, request: PipelineInput) -> ArmResult:
    cfg = request.config
    system = resolve_system(request.system)
    generations = []
    suggestions = []
    for _ in range(cfg.num_suggestions):
        messages = build_direct_messages(request.message, cfg.target_words, system)
        response = client(LLMRequest(messages=messages, params=request.params))
        generations.append(as_generation(response))
        suggestions.append(Suggestion(text=parse_direct(response.text)))
    return ArmResult(NAME, tuple(generations), tuple(suggestions))
