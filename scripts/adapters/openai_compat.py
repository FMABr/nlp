"""Adapter for the OpenAI Chat Completions API and compatible servers.

Because so many local runtimes (Ollama, vLLM, LM Studio, llama.cpp's server,
LocalAI, ...) speak the OpenAI wire protocol, this single adapter covers both
the hosted OpenAI API and locally-run open-source models: just point
``base_url`` at the local server and use any placeholder ``api_key`` it accepts.
"""

from __future__ import annotations

from ..domain import LLMRequest, LLMResponse

_PROVIDER = "openai"


def make_openai_client(
    model: str = "gpt-4o-mini",
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    provider: str = _PROVIDER,
    **client_kwargs: object,
):
    """Build a client backed by the ``openai`` SDK.

    Parameters
    ----------
    model:
        Model name to request (e.g. ``gpt-4o-mini``, or ``llama3.1`` on Ollama).
    api_key:
        API key. For local servers any non-empty placeholder usually works.
    base_url:
        Override the API endpoint to target a local OpenAI-compatible server,
        e.g. ``http://localhost:11434/v1`` for Ollama.
    provider:
        Label recorded on responses; override to distinguish e.g. ``ollama``.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - depends on env
        raise RuntimeError(
            "The 'openai' package is required for the openai adapter. "
            "Install it with: uv pip install openai"
        ) from exc

    sdk = OpenAI(api_key=api_key, base_url=base_url, **client_kwargs)  # type: ignore[arg-type]

    def client(request: LLMRequest) -> LLMResponse:
        params = request.params
        # Decoding settings are sent explicitly (not left to API defaults) so the
        # configuration is pinned and recorded; see GenerationParams for rationale.
        kwargs: dict[str, object] = {
            "model": model,
            "messages": [
                {"role": m.role.value, "content": m.content} for m in request.messages
            ],
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        # Seed is forwarded only when supplied; by default we leave it unset so
        # samples vary across runs (OpenAI honours `seed` on a best-effort basis).
        if params.seed is not None:
            kwargs["seed"] = params.seed

        completion = sdk.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        choice = completion.choices[0]
        text = choice.message.content or ""
        usage = (
            {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }
            if completion.usage
            else None
        )
        return LLMResponse(
            text=text,
            model=getattr(completion, "model", model),
            provider=provider,
            usage=usage,
            raw=completion.model_dump() if hasattr(completion, "model_dump") else None,
        )

    return client
