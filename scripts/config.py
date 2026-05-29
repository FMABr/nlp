"""Wiring -- turn a provider name + environment into a configured client.

This is the one module allowed to read the environment. It keeps the rest of the
codebase free of ``os.environ`` lookups so the core stays pure and testable.
"""

from __future__ import annotations

import os
from typing import Sequence

from .adapters.registry import available_providers, get_factory
from .modes.registry import available_modes, default_modes, get_mode
from .ports import LLMClient, PromptingMode

# Per-provider mapping of factory keyword -> environment variable name.
_ENV_MAP: dict[str, dict[str, str]] = {
    "openai": {
        "api_key": "OPENAI_API_KEY",
        "base_url": "OPENAI_BASE_URL",
        "model": "OPENAI_MODEL",
    },
    "anthropic": {
        "api_key": "ANTHROPIC_API_KEY",
        "base_url": "ANTHROPIC_BASE_URL",
        "model": "ANTHROPIC_MODEL",
    },
    "nvidia": {
        "api_key": "NVIDIA_API_KEY",
        "base_url": "NVIDIA_BASE_URL",
        "model": "NVIDIA_MODEL",
    },
}


def _load_dotenv() -> None:
    """Load a local ``.env`` file if python-dotenv is installed (best-effort)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def _options_from_env(provider: str) -> dict[str, str]:
    """Collect non-empty options for ``provider`` from the environment."""
    options: dict[str, str] = {}
    for key, env_var in _ENV_MAP.get(provider, {}).items():
        value = os.environ.get(env_var)
        if value:
            options[key] = value
    return options


def build_client(provider: str, /, **overrides: object) -> LLMClient:
    """Construct a client for ``provider``.

    Configuration precedence: explicit ``overrides`` win over environment
    variables, which win over the adapter's own defaults. Unknown providers
    raise a helpful :class:`KeyError` listing what is available.
    """
    _load_dotenv()
    factory = get_factory(provider)
    options: dict[str, object] = {**_options_from_env(provider), **overrides}
    return factory(**options)


def list_providers() -> tuple[str, ...]:
    """Return the names of all registered LLM providers."""
    return available_providers()


def list_modes() -> tuple[str, ...]:
    """Return the names of all registered prompting modes."""
    return available_modes()


def build_modes(names: Sequence[str] | None = None) -> tuple[PromptingMode, ...]:
    """Resolve mode ``names`` to mode callables (defaults to all modes)."""
    if not names:
        return tuple(mode for _, mode in default_modes())
    return tuple(get_mode(name) for name in names)
