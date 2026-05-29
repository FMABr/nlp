"""Adapter for NVIDIA NIM (``integrate.api.nvidia.com``).

NVIDIA NIM hosts a catalogue of LLMs behind an **OpenAI-compatible** API, so this
adapter is a thin configuration of the OpenAI-compatible client
(:func:`scripts.adapters.openai_compat.make_openai_client`): it points
``base_url`` at the NIM endpoint, reads the NGC key from ``NVIDIA_API_KEY``, and
labels responses with the ``nvidia`` provider so results stay distinguishable
from plain OpenAI runs. Because it rides on the ``openai`` SDK, that SDK's
version is what gets recorded in each result's provenance.
"""

from __future__ import annotations

_PROVIDER = "nvidia"
_DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
# NIM model ids are namespaced (e.g. "meta/llama-3.1-8b-instruct",
# "nvidia/llama-3.1-nemotron-70b-instruct"). Override with --model / NVIDIA_MODEL.
_DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"


def make_nvidia_client(
    model: str = _DEFAULT_MODEL,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    **client_kwargs: object,
):
    """Build a client backed by NVIDIA NIM via the OpenAI-compatible API."""
    from .openai_compat import make_openai_client

    return make_openai_client(
        model=model,
        api_key=api_key,
        base_url=base_url or _DEFAULT_BASE_URL,
        provider=_PROVIDER,
        **client_kwargs,
    )
