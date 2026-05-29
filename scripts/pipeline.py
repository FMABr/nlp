"""Pipeline composition -- run one LLM client through a set of prompting modes.

This is the composition root that wires the two ports together. Given a
configured :class:`~scripts.ports.LLMClient`, a :class:`~scripts.domain.PipelineInput`
(the last message the user received), and a selection of
:class:`~scripts.ports.PromptingMode` adapters, :func:`run_pipeline` produces a
:class:`PipelineResult` holding one :class:`~scripts.domain.ArmResult` per mode.

It performs no I/O beyond calling the client, and depends on neither a concrete
backend nor a concrete mode -- only on the ports.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from .domain import ArmResult, PipelineInput
from .ports import LLMClient, PromptingMode


@dataclass(frozen=True)
class PipelineResult:
    """A complete, self-describing record of one evaluation run."""

    id: str
    created_at: str
    provider: str
    model: str
    input: PipelineInput
    arms: tuple[ArmResult, ...]

    def arm(self, method: str) -> ArmResult | None:
        """Return the arm produced by ``method``, or ``None`` if absent."""
        return next((a for a in self.arms if a.method == method), None)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_modes() -> tuple[PromptingMode, ...]:
    # Imported lazily so the core stays decoupled from concrete modes.
    from .modes.registry import default_modes

    return tuple(mode for _, mode in default_modes())


def run_pipeline(
    client: LLMClient,
    pipeline_input: PipelineInput,
    modes: Sequence[PromptingMode] | None = None,
) -> PipelineResult:
    """Run ``pipeline_input`` through each mode with ``client``.

    ``modes`` defaults to every registered prompting mode (direct, sequence,
    verbalized sampling). Provider/model are taken from the first generation.
    """
    selected = tuple(modes) if modes is not None else _default_modes()
    arms = tuple(mode(client, pipeline_input) for mode in selected)

    head = next(
        (g for arm in arms for g in arm.generations),
        None,
    )
    return PipelineResult(
        id=uuid.uuid4().hex,
        created_at=_now_iso(),
        provider=head.provider if head else "unknown",
        model=head.model if head else "unknown",
        input=pipeline_input,
        arms=arms,
    )
