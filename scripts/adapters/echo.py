"""A dependency-free fake client.

Useful for exercising the whole pipeline -- every prompting mode, parsing and
storage -- without any API key, network access or model download. It is
deterministic, so it is also handy in tests.

It inspects the prompt to detect which prompting mode produced it (direct,
sequence, or verbalized sampling) and fabricates a correspondingly-shaped reply
(plain text, a Python list, or ``{"responses": [...]}`` JSON), honouring the
requested number of suggestions, so the downstream parsers have realistic input.
"""

from __future__ import annotations

import json
import re

from ..domain import LLMRequest, LLMResponse, Role

_PROVIDER = "echo"
_COUNT_RE = re.compile(r"Gere\s+(\d+)\s+respostas", re.IGNORECASE)


def _requested_count(prompt: str, default: int = 5) -> int:
    match = _COUNT_RE.search(prompt)
    return int(match.group(1)) if match else default


def make_echo_client(model: str = "echo-1", **_ignored: object):
    """Build a deterministic echo client.

    Extra keyword arguments are accepted and ignored so the echo client is a
    drop-in stand-in for any real adapter in the registry.
    """

    def client(request: LLMRequest) -> LLMResponse:
        prompt = next(
            (m.content for m in reversed(request.messages) if m.role is Role.USER),
            "",
        )

        if '"responses"' in prompt:  # verbalized sampling prompt
            n = _requested_count(prompt)
            text = json.dumps(
                {
                    "responses": [
                        {"text": f"[echo] sugestão VS {i + 1}", "probability": round(1.0 / (i + 2), 3)}
                        for i in range(n)
                    ]
                },
                ensure_ascii=False,
            )
        elif "lista Python" in prompt:  # sequence prompt
            n = _requested_count(prompt)
            text = json.dumps(
                [f"[echo] sugestão {i + 1}" for i in range(n)], ensure_ascii=False
            )
        else:  # direct prompt -- a single reply
            text = "[echo] resposta sugerida"

        return LLMResponse(
            text=text,
            model=model,
            provider=_PROVIDER,
            usage={"prompt_chars": len(prompt), "completion_chars": len(text)},
            raw={"prompt": prompt},
        )

    return client
