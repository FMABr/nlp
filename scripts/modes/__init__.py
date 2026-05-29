"""Adapters for the :class:`~scripts.ports.PromptingMode` port.

Each module exposes a mode -- a callable ``(LLMClient, PipelineInput) ->
ArmResult`` -- that knows how to build its prompt(s), how many times to call the
LLM, and how to parse the reply into suggestions. The :mod:`registry` wires them
to names so they can be selected at runtime, mirroring the LLM-adapter registry.
"""

from .direct import direct_mode
from .sequence import sequence_mode
from .verbalized_sampling import verbalized_sampling_mode

__all__ = ["direct_mode", "sequence_mode", "verbalized_sampling_mode"]
