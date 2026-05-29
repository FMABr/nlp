"""The two ports the pipeline is built around.

The design is ports-&-adapters with **two orthogonal seams**:

* :class:`LLMClient` -- *which model answers*. An adapter turns an
  :class:`~scripts.domain.LLMRequest` into an
  :class:`~scripts.domain.LLMResponse` (OpenAI, Anthropic, a local server, a
  fake, ...).
* :class:`PromptingMode` -- *how the model is prompted*. A mode turns a
  :class:`~scripts.domain.PipelineInput` into an
  :class:`~scripts.domain.ArmResult` by driving an ``LLMClient`` one or more
  times (direct, sequence, verbalized sampling, ...).

Because they are separate ports you can change the mode without touching the
LLM, and change the LLM without touching the mode. Both are modelled as plain
callables so adapters can be factory functions / closures rather than classes.
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

from .domain import ArmResult, LLMRequest, LLMResponse, PipelineInput


@runtime_checkable
class LLMClient(Protocol):
    """A configured, ready-to-call generation function (the *which model* port)."""

    def __call__(self, request: LLMRequest) -> LLMResponse: ...


@runtime_checkable
class PromptingMode(Protocol):
    """A prompting strategy (the *how to prompt* port).

    A mode receives the LLM client to use and the input to act on, and returns a
    single arm's worth of suggestions. It is responsible for building the right
    prompt(s), deciding how many times to call the client, and parsing the
    reply(ies) into :class:`~scripts.domain.Suggestion` objects.
    """

    def __call__(self, client: LLMClient, request: PipelineInput) -> ArmResult: ...


# Factories build configured adapters from keyword options. These are the units
# the registries store and the seams where concrete adapters plug in.
LLMClientFactory = Callable[..., LLMClient]
