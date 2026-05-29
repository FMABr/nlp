"""Core domain types -- the shared vocabulary of both ports.

These are immutable (``frozen``) dataclasses with no behaviour and no dependency
on any concrete backend or prompting strategy. They split into two levels:

* **LLM level** -- ``Message``, ``LLMRequest``, ``LLMResponse`` (what the
  :class:`~scripts.ports.LLMClient` port speaks);
* **suggestion level** -- ``ExperimentConfig``, ``PipelineInput``,
  ``Suggestion``, ``Generation``, ``ArmResult`` (what the
  :class:`~scripts.ports.PromptingMode` port speaks).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


# --------------------------------------------------------------------------- #
# LLM level
# --------------------------------------------------------------------------- #


class Role(str, Enum):
    """Who authored a message in a conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class Message:
    """A single conversational turn."""

    role: Role
    content: str


@dataclass(frozen=True)
class GenerationParams:
    """Backend-agnostic decoding parameters, sent explicitly to every adapter.

    The defaults are fixed and documented for reproducibility. They are
    *deliberately not* a deterministic configuration: we want responses to vary
    across runs, since the whole point of studying Verbalized Sampling is to
    observe the diversity of what the model samples.

    * ``temperature = 1.0`` -- sample from the model's distribution undistorted;
      lowering it (toward greedy/temp-0) would suppress exactly the diversity we
      are measuring.
    * ``top_p = 1.0`` -- no nucleus truncation, so the full distribution is
      reachable. Sent explicitly (rather than left to backend defaults) so the
      decoding is pinned regardless of provider.
    * ``seed = None`` -- intentionally unset. We do *not* fix a seed; differing
      generations between runs are expected and desired. When a backend supports
      a seed and one is supplied, the adapter forwards it.
    * ``max_tokens = 1024`` -- generous headroom for a JSON list of short replies.
    """

    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: int | None = None


@dataclass(frozen=True)
class LLMRequest:
    """A fully-formed request handed to an :class:`~scripts.ports.LLMClient`."""

    messages: tuple[Message, ...]
    params: GenerationParams = field(default_factory=GenerationParams)


@dataclass(frozen=True)
class LLMResponse:
    """The result of a single generation.

    ``raw`` carries the backend's untouched payload for debugging and is
    excluded from equality so two responses compare by their meaningful fields.
    """

    text: str
    model: str
    provider: str
    usage: Mapping[str, int] | None = None
    raw: object | None = field(default=None, compare=False, repr=False)


# --------------------------------------------------------------------------- #
# Suggestion level
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ExperimentConfig:
    """Knobs shared across the prompting modes.

    Attributes
    ----------
    num_suggestions:
        How many reply suggestions to produce per input message (per mode).
    target_words:
        Approximate length, in words, requested for each suggestion.
    probability_tuning:
        Verbalized-Sampling-only: if set, the model is told to only return
        candidates whose verbalized probability is below this value. Lower
        thresholds push the model toward more diverse / creative suggestions.
    """

    num_suggestions: int = 5
    target_words: int = 15
    probability_tuning: float | None = None


@dataclass(frozen=True)
class PipelineInput:
    """Everything a prompting mode needs: a received message + configuration."""

    message: str
    category: str | None = None
    message_id: str | None = None
    system: str | None = None  # falls back to DEFAULT_SYSTEM_PROMPT when None
    params: GenerationParams = field(default_factory=GenerationParams)
    config: ExperimentConfig = field(default_factory=ExperimentConfig)


@dataclass(frozen=True)
class Suggestion:
    """A single suggested reply. ``probability`` is only set for the VS mode."""

    text: str
    probability: float | None = None


@dataclass(frozen=True)
class Generation:
    """One raw LLM call made within a mode."""

    text: str
    model: str
    provider: str
    usage: Mapping[str, int] | None = None


@dataclass(frozen=True)
class ArmResult:
    """The output of one prompting mode.

    ``generations`` holds the raw LLM call(s) -- several for a mode that repeats
    a prompt, one for a mode that asks for everything at once -- while
    ``suggestions`` holds the parsed, ready-to-show replies.
    """

    method: str
    generations: tuple[Generation, ...]
    suggestions: tuple[Suggestion, ...]


def as_generation(response: LLMResponse) -> Generation:
    """Project an :class:`LLMResponse` onto the persisted :class:`Generation`."""
    return Generation(
        text=response.text,
        model=response.model,
        provider=response.provider,
        usage=response.usage,
    )
