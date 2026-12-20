"""Provider abstractions for the HotWaterGas AI service.

Only this sub-package is allowed to import the underlying provider SDK.
The route and service layers depend on the abstract interfaces in
:mod:`app.providers.base` so a backend can be replaced (or mocked)
without rewriting business logic.

Provider selection
------------------
``Settings.llm_provider`` chooses the backend:

``groq``
    The hosted GroqCloud backend. It is the production provider: it
    requires ``GROQ_API_KEY`` and ``GROQ_MODEL_ID`` and reaches a remote
    service over HTTPS.

``ollama``
    The local, free, offline provider. It is used during development and
    by the test suite. No credential is required and no paid API is
    called.

``gemini``
    A legacy value that is still accepted so an existing deployment's
    setting does not become unparseable, but the backend behind it has
    been removed. Selecting it fails closed.

There is **no automatic fallback** between them. A failing provider
surfaces as a controlled domain error; the service never silently
switches models or backends.
"""

from __future__ import annotations

from app.config import Settings
from app.providers.base import StructuredProvider
from app.providers.groq import GroqProvider, build_groq_provider
from app.providers.ollama import OllamaProvider, build_ollama_provider


def build_structured_provider(settings: Settings) -> StructuredProvider:
    """Construct the structured provider for the selected backend.

    Exactly one provider is built, and the selection is explicit: an
    unknown or unimplemented value raises rather than being silently
    downgraded to another backend. In particular, selecting Groq never
    falls back to Ollama - a fallback would hide a misconfigured
    deployment behind a working local server.
    """

    if settings.llm_provider == "groq":
        return build_groq_provider(settings)

    if settings.llm_provider == "ollama":
        return build_ollama_provider(settings)

    from app.errors import MissingOllamaConfigError

    raise MissingOllamaConfigError(
        "The selected provider does not support structured generation."
    )


__all__ = [
    "StructuredProvider",
    "OllamaProvider",
    "GroqProvider",
    "build_ollama_provider",
    "build_groq_provider",
    "build_structured_provider",
]
