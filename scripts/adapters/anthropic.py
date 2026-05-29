"""Adapter for Anthropic's Messages API.

Anthropic treats the system prompt as a top-level parameter rather than a
message in the list, so this adapter splits any ``system`` messages out before
sending.
"""

from __future__ import annotations

from ..domain import LLMRequest, LLMResponse, Role

_PROVIDER = "anthropic"


def make_anthropic_client(
    model: str = "claude-opus-4-8",
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    **client_kwargs: object,
):
    """Build a client backed by the ``anthropic`` SDK."""
    try:
        from anthropic import Anthropic
    except ImportError as exc:  # pragma: no cover - depends on env
        raise RuntimeError(
            "The 'anthropic' package is required for the anthropic adapter. "
            "Install it with: uv pip install anthropic"
        ) from exc

    sdk = Anthropic(api_key=api_key, base_url=base_url, **client_kwargs)  # type: ignore[arg-type]

    def client(request: LLMRequest) -> LLMResponse:
        params = request.params
        system = "\n\n".join(
            m.content for m in request.messages if m.role is Role.SYSTEM
        )
        turns = [
            {"role": m.role.value, "content": m.content}
            for m in request.messages
            if m.role is not Role.SYSTEM
        ]
        # Decoding settings are sent explicitly (not left to API defaults) so the
        # configuration is pinned and recorded; see GenerationParams for rationale.
        # Note: the Anthropic Messages API exposes no seed, so runs are inherently
        # non-deterministic regardless of GenerationParams.seed.
        kwargs: dict[str, object] = {
            "model": model,
            "messages": turns,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
        }
        if system:
            kwargs["system"] = system

        message = sdk.messages.create(**kwargs)  # type: ignore[arg-type]
        text = "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        )
        usage = (
            {
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
            }
            if message.usage
            else None
        )
        return LLMResponse(
            text=text,
            model=getattr(message, "model", model),
            provider=_PROVIDER,
            usage=usage,
            raw=message.model_dump() if hasattr(message, "model_dump") else None,
        )

    return client
