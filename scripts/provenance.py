"""Provenance capture for reproducibility.

Every result file records *what produced it and when*, so that if a future LLM
API change or a library upgrade alters the numbers, a reproducer can pinpoint
the difference:

* **generation** provenance -- Python / platform and the exact version of the
  LLM SDK used to call the model (captured when a result is serialised);
* **evaluation** provenance -- the date, the reference perplexity model, and the
  exact versions of the metric libraries (captured when metrics are computed).

Dates are UTC ISO-8601. Versions come from the installed package metadata, so
they reflect what actually ran -- pair this with the pinned ``requirements.txt``.
"""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from importlib import metadata

# Maps an LLM provider to the distribution whose version determines its API
# behaviour. ``echo`` is the built-in fake and has no external SDK.
_PROVIDER_PACKAGES: dict[str, str | None] = {
    "echo": None,
    "openai": "openai",
    "anthropic": "anthropic",
    # NIM talks via the OpenAI-compatible API, so the openai SDK version is what
    # determines its client behaviour.
    "nvidia": "openai",
}

# Libraries whose versions affect the automatic metrics.
_METRIC_PACKAGES = ("nltk", "transformers", "torch")


def now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def package_version(distribution: str) -> str | None:
    """Installed version of ``distribution``, or ``None`` if absent."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _environment() -> dict[str, str]:
    return {"python": platform.python_version(), "platform": platform.platform()}


def generation_provenance(provider: str) -> dict:
    """Provenance for a generation run made through ``provider``."""
    package = _PROVIDER_PACKAGES.get(provider, provider)
    sdk = (
        {"package": package, "version": package_version(package)}
        if package
        else None
    )
    return {**_environment(), "llm_sdk": sdk}


def evaluation_provenance(perplexity_model: str) -> dict:
    """Provenance for an automatic-metrics run."""
    return {
        "evaluated_at": now_iso(),
        "perplexity_model": perplexity_model,
        **_environment(),
        "library_versions": {pkg: package_version(pkg) for pkg in _METRIC_PACKAGES},
    }
