"""Concrete adapters implementing the :class:`~scripts.ports.LLMClient` port.

Each adapter exposes a ``make_*_client(**options) -> LLMClient`` factory. Heavy
third-party SDKs are imported *inside* the factory so that importing this
package never requires a backend to be installed -- only the adapter you
actually call needs its dependency present.
"""

from .echo import make_echo_client

__all__ = ["make_echo_client"]
