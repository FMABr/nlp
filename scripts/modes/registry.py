"""Registry mapping prompting-mode names to modes.

The plug-and-play seam for the :class:`~scripts.ports.PromptingMode` port,
mirroring :mod:`scripts.adapters.registry` for the LLM port. To add a strategy,
write a mode callable and register it here (or via :func:`register_mode`).
Insertion order is preserved so :func:`default_modes` runs them in a stable,
meaningful order.
"""

from __future__ import annotations

from ..ports import PromptingMode
from .direct import NAME as DIRECT, direct_mode
from .sequence import NAME as SEQUENCE, sequence_mode
from .verbalized_sampling import NAME as VS, verbalized_sampling_mode

_REGISTRY: dict[str, PromptingMode] = {
    DIRECT: direct_mode,
    SEQUENCE: sequence_mode,
    VS: verbalized_sampling_mode,
}


def register_mode(name: str, mode: PromptingMode) -> None:
    """Register (or override) a prompting mode under ``name``."""
    _REGISTRY[name] = mode


def get_mode(name: str) -> PromptingMode:
    """Look up a mode, raising a helpful error if unknown."""
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(_REGISTRY)
        raise KeyError(f"Unknown prompting mode '{name}'. Known modes: {known}.") from None


def available_modes() -> tuple[str, ...]:
    """Return the names of all registered modes, in registration order."""
    return tuple(_REGISTRY)


def default_modes() -> tuple[tuple[str, PromptingMode], ...]:
    """Return ``(name, mode)`` pairs for every registered mode."""
    return tuple(_REGISTRY.items())
