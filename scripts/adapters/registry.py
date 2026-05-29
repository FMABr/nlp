"""Registry mapping provider names to client factories.

This is the plug-and-play seam: to add a backend, write a ``make_*_client``
factory and register it here (or call :func:`register_factory` at runtime). The
factory functions referencing optional SDKs are imported lazily so registering
never forces an SDK import.
"""

from __future__ import annotations

from typing import Callable

from ..ports import LLMClient, LLMClientFactory
from .echo import make_echo_client


def _make_openai(**options: object) -> LLMClient:
    from .openai_compat import make_openai_client

    return make_openai_client(**options)  # type: ignore[arg-type]


def _make_anthropic(**options: object) -> LLMClient:
    from .anthropic import make_anthropic_client

    return make_anthropic_client(**options)  # type: ignore[arg-type]


def _make_nvidia(**options: object) -> LLMClient:
    from .nvidia import make_nvidia_client

    return make_nvidia_client(**options)  # type: ignore[arg-type]


_REGISTRY: dict[str, LLMClientFactory] = {
    "echo": make_echo_client,
    "openai": _make_openai,
    "anthropic": _make_anthropic,
    "nvidia": _make_nvidia,
}


def register_factory(name: str, factory: LLMClientFactory) -> None:
    """Register (or override) a provider factory under ``name``."""
    _REGISTRY[name] = factory


def get_factory(name: str) -> LLMClientFactory:
    """Look up a provider factory, raising a helpful error if unknown."""
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown provider '{name}'. Known providers: {known}.") from None


def available_providers() -> tuple[str, ...]:
    """Return the names of all registered providers."""
    return tuple(sorted(_REGISTRY))
