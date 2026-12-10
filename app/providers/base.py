"""Provider contracts shared by every backend adapter.

The protocols live in their own module so the concrete adapter
(``ollama.py``) and the factory in ``app/providers/__init__.py`` can
import them without a circular import.

One contract exists:

``StructuredProvider``
    The contract every retained generation route uses: it returns a
    parsed, schema-shaped mapping. Schema-constrained output is
    *structural* assistance only — it guarantees the shape of the
    document, never the truth of its contents.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Protocol, runtime_checkable


@runtime_checkable
class StructuredProvider(Protocol):
    """Minimal contract for a provider that returns a structured draft.

    Implementations MUST raise a :class:`app.errors.ProviderError`
    subclass on failure. They MUST NOT raise raw transport exceptions:
    the route layer only knows about our own hierarchy.
    """

    @property
    def model_id(self) -> str:
        """The model id that produced the result."""
        ...

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Return the parsed structured payload, or raise a domain error.

        Parameters
        ----------
        system_prompt, user_prompt, json_schema:
            The request. Unchanged.
        cancel_event:
            An **optional** cancellation signal.

            When it is supplied, the provider MUST stop the underlying
            upstream work as promptly as its transport allows and MUST
            raise :class:`app.errors.GenerationCancelledError` rather
            than any other error.

            The parameter is optional and keyword-only with a default
            of ``None``, so an existing provider that does not accept
            it is still a valid implementation of this protocol: the
            contract is widened, never narrowed. A provider that
            ignores the event is **not** wrong — it simply cannot
            abort the upstream request, and the cancellation then
            takes effect at the next boundary the service controls.
        """
        ...


__all__ = ["StructuredProvider"]
