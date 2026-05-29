"""Rate-limiting + retry decorator for the :class:`~scripts.ports.LLMClient` port.

Hosted endpoints (e.g. NVIDIA NIM's free tier) impose request-rate limits, and
repeatedly tripping them risks throttling or losing access. This decorator wraps
any ``LLMClient`` with two protections:

* **proactive spacing** -- enforce a minimum interval between the *starts* of
  consecutive calls, so a dataset sweep never bursts the endpoint;
* **reactive backoff** -- on a retryable error (HTTP 429 / 408 / 409 / 5xx, or a
  timeout / connection error) wait with exponential backoff + jitter, honouring
  a ``Retry-After`` header when present, then try again up to ``max_retries``.

It is provider-agnostic: retryability is detected by duck-typing on the
exception (status code / class name), so there is no hard dependency on any SDK.
"""

from __future__ import annotations

import random
import time

from ..domain import LLMRequest, LLMResponse
from ..ports import LLMClient

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
_RETRYABLE_NAMES = {
    "RateLimitError",
    "APITimeoutError",
    "APIConnectionError",
    "InternalServerError",
}


def _is_retryable(exc: Exception) -> bool:
    if type(exc).__name__ in _RETRYABLE_NAMES:
        return True
    return getattr(exc, "status_code", None) in _RETRYABLE_STATUS


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        value = headers.get("retry-after")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def with_rate_limit(
    client: LLMClient,
    *,
    min_interval: float = 0.0,
    max_retries: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    sleep=time.sleep,
) -> LLMClient:
    """Wrap ``client`` with proactive spacing and retry-with-backoff.

    Parameters
    ----------
    min_interval:
        Minimum seconds between the starts of consecutive calls (``0`` disables
        spacing -- fine for the local ``echo`` backend).
    max_retries:
        Maximum retries per call on retryable errors before giving up.
    base_delay, max_delay:
        Exponential backoff is ``min(max_delay, base_delay * 2**attempt)`` plus
        up to 1s of jitter; a server ``Retry-After`` takes precedence if larger.
    """
    state = {"last_start": 0.0}

    def throttled(request: LLMRequest) -> LLMResponse:
        attempt = 0
        while True:
            wait = min_interval - (time.monotonic() - state["last_start"])
            if wait > 0:
                sleep(wait)
            state["last_start"] = time.monotonic()
            try:
                return client(request)
            except Exception as exc:  # noqa: BLE001 - re-raised unless retryable
                if not _is_retryable(exc) or attempt >= max_retries:
                    raise
                delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0, 1)
                retry_after = _retry_after_seconds(exc)
                if retry_after is not None:
                    delay = max(delay, retry_after)
                sleep(delay)
                attempt += 1

    return throttled
