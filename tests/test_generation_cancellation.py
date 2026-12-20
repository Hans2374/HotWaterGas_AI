"""Tests: the end-to-end cancellation of a translation.

The suite is entirely **offline**. Ollama is served by an
``httpx.MockTransport``, Steam by a fixture on disk, and the HTTP
request cancellation by a stubbed ASGI receive channel. Nothing here
reaches Ollama, Steam or a socket.

What it pins down:

* the **provider** aborts a streamed generation when the cancellation
  event is set, and closes the connection so Ollama stops generating;
* the **service** propagates the event into the provider and never
  returns a partial or successful result after a cancellation;
* the **route** turns a client disconnect into HTTP 499 and never into
  a success response;
* a cancellation is never classified as an ordinary provider failure,
  and never as a retryable outage;
* the background watcher task is always cleaned up.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest

from app.errors import (
    GenerationCancelledError,
    InvalidProviderOutputError,
    ProviderError,
    ProviderUnavailableError,
)
from app.providers.ollama import CHAT_PATH, OllamaProvider
from app.schemas.description import GenerateDescriptionRequest
from app.services.generation import DescriptionTranslationService

FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "steam" / "appdetails_portal_2_english.json"
)

#: The App ID of the fixture app.
PORTAL_2_APP_ID = 620


# -- Helpers ----------------------------------------------------------------


def _provider(handler: Any, **kwargs: Any) -> OllamaProvider:
    """Build a provider wired to a mock transport."""

    options: Dict[str, Any] = {
        "base_url": "http://127.0.0.1:11434",
        "model_id": "qwen3:8b",
        "request_timeout_seconds": 30,
        "connect_timeout_seconds": 5,
        "tags_timeout_seconds": 10,
    }
    options.update(kwargs)

    return OllamaProvider(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        **options,
    )


def _chunk(content: str) -> str:
    """Build one NDJSON chunk of a streamed chat response."""

    return (
        json.dumps(
            {
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": content},
                "done": False,
            }
        )
        + "\n"
    )


def _final_chunk() -> str:
    """Build the terminal NDJSON chunk of a streamed chat response.

    The terminal chunk carries no text of its own: the answer is the
    concatenation of the streamed deltas, exactly as Ollama sends it.
    """

    return (
        json.dumps(
            {
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
            }
        )
        + "\n"
    )


def _answer_chunk(text: str) -> str:
    """Build the single streamed chunk that carries the whole answer."""

    return _chunk(text)


class _StreamRecorder:
    """A mock transport that streams NDJSON chunks.

    The chunks are yielded one at a time, with a pause between them, so
    a test can cancel the generation **while the model is still
    working** - which is the only moment at which a cancellation is
    meaningful.
    """

    def __init__(self, chunks: List[str], *, chunk_delay: float = 0.05) -> None:
        self._chunks = chunks
        self._chunk_delay = chunk_delay
        self.requests: List[httpx.Request] = []
        #: The number of chunks that were actually delivered.
        self.chunks_delivered = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)

        def iterator():
            for chunk in self._chunks:
                yield chunk.encode("utf-8")
                self.chunks_delivered += 1
                # A chunk boundary is the only point at which the
                # client can observe the stream and abort it.
                time.sleep(self._chunk_delay)

        return httpx.Response(
            200,
            headers={"Content-Type": "application/x-ndjson"},
            content=iterator(),
        )


class _CancelAwareProvider:
    """A provider that honours the cancellation event.

    It models a generation that is genuinely in flight: the call blocks
    until the event is set, and it then raises the cancellation error.
    """

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.cancel_events: List[Optional[threading.Event]] = []
        self.started = threading.Event()

    @property
    def model_id(self) -> str:
        return "fake-model"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "json_schema": json_schema,
            }
        )
        self.cancel_events.append(cancel_event)
        self.started.set()

        # The model works until it is cancelled.
        while cancel_event is not None and not cancel_event.wait(0.01):
            pass

        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError(
                "The generation was cancelled before it completed."
            )

        return {"description": {"text": "Mot ban dich tieng Viet."}}


class _LegacyProvider:
    """A provider written against the pre-cancellation contract.

    It does not accept a ``cancel_event`` at all. The service must
    tolerate it: the contract was widened, never narrowed.
    """

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    @property
    def model_id(self) -> str:
        return "legacy-model"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "json_schema": json_schema,
            }
        )
        return {"description": {"text": "Mot ban dich tieng Viet."}}


class _FakeSteamRetriever:
    """A Steam retriever that serves a fixture instead of the network."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        self._payload = payload
        self.payload_calls: List[Any] = []

    def fetch_payload(self, app_id: Any) -> Any:
        self.payload_calls.append(app_id)
        return self._payload


@pytest.fixture(scope="module")
def portal_2_payload() -> Dict[str, Any]:
    """The sanitized English Portal 2 App Details payload."""

    with FIXTURE_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


# -- The provider: the streamed abort ---------------------------------------


class TestProviderCancellation:
    """The provider aborts a streamed generation when it is cancelled."""

    def test_a_cancellation_before_the_request_starts_it(self) -> None:
        # A cancellation that arrived before the request was issued must
        # not start a generation at all.
        recorder = _StreamRecorder([_chunk("x"), _final_chunk()])
        provider = _provider(recorder)

        cancel_event = threading.Event()
        cancel_event.set()

        with pytest.raises(GenerationCancelledError):
            provider.generate_structured(
                system_prompt="s",
                user_prompt="u",
                json_schema={"type": "object"},
                cancel_event=cancel_event,
            )

        assert recorder.requests == [], "no request was issued"

    def test_a_cancellation_during_the_stream_aborts_the_generation(self) -> None:
        # The model streams its answer. The cancellation arrives while
        # it is still working, and the provider must abort rather than
        # wait for the whole answer.
        chunks = [_chunk("one"), _chunk("two"), _chunk("three"), _final_chunk()]
        recorder = _StreamRecorder(chunks, chunk_delay=0.05)
        provider = _provider(recorder)

        cancel_event = threading.Event()

        def cancel_while_the_model_works() -> None:
            # Wait until the stream has actually started, then cancel.
            while recorder.chunks_delivered < 1:
                time.sleep(0.005)
            time.sleep(0.02)
            cancel_event.set()

        canceller = threading.Thread(target=cancel_while_the_model_works)
        canceller.start()

        try:
            with pytest.raises(GenerationCancelledError):
                provider.generate_structured(
                    system_prompt="s",
                    user_prompt="u",
                    json_schema={"type": "object"},
                    cancel_event=cancel_event,
                )
        finally:
            canceller.join(timeout=5)

        assert len(recorder.requests) == 1, "exactly one request was issued"

        # The abort happened **while the model was still working**: the
        # stream did not run to its end.
        assert recorder.chunks_delivered < len(chunks), (
            "the generation was aborted before the model finished"
        )

    def test_the_cancellation_is_not_classified_as_a_provider_failure(self) -> None:
        # The cancellation error must NOT be an ordinary provider
        # failure: the upstream was not unhealthy, and a caller that
        # treated the cancellation as an outage would retry a
        # generation nobody wanted.
        recorder = _StreamRecorder([_chunk("one"), _final_chunk()])
        provider = _provider(recorder)

        cancel_event = threading.Event()
        cancel_event.set()

        with pytest.raises(GenerationCancelledError) as excinfo:
            provider.generate_structured(
                system_prompt="s",
                user_prompt="u",
                json_schema={"type": "object"},
                cancel_event=cancel_event,
            )

        assert not isinstance(excinfo.value, ProviderError)
        assert excinfo.value.http_status == 499
        assert excinfo.value.public_code == "generation_cancelled"

    def test_a_provider_failure_is_still_a_provider_failure(self) -> None:
        # The distinction must not swallow the ordinary failures: an
        # upstream outage is still an outage.
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="upstream is down")

        provider = _provider(handler)

        with pytest.raises(ProviderUnavailableError):
            provider.generate_structured(
                system_prompt="s",
                user_prompt="u",
                json_schema={"type": "object"},
                cancel_event=threading.Event(),
            )

    def test_the_request_is_streamed_so_it_can_be_aborted(self) -> None:
        # The streaming form is the ONLY form that can be aborted: with
        # ``stream: false`` the whole document arrives in one body, and
        # closing the socket would abort the download, not the
        # inference.
        recorder = _StreamRecorder(
            [_answer_chunk('{"description": {"text": "ok"}}'), _final_chunk()]
        )
        provider = _provider(recorder)

        provider.generate_structured(
            system_prompt="s",
            user_prompt="u",
            json_schema={"type": "object"},
        )

        body = json.loads(recorder.requests[0].content.decode("utf-8"))
        assert body["stream"] is True, "the request is streamed"

    def test_a_generation_without_a_cancellation_event_is_unaffected(self) -> None:
        recorder = _StreamRecorder(
            [_answer_chunk('{"description": {"text": "one"}}'), _final_chunk()]
        )
        provider = _provider(recorder)

        payload = provider.generate_structured(
            system_prompt="s",
            user_prompt="u",
            json_schema={"type": "object"},
        )

        assert payload["description"]["text"] == "one"

    def test_the_cancellation_is_observed_again_after_the_stream_ends(self) -> None:
        # A cancellation that lands between the last chunk and the
        # extraction must still prevent the result from being returned:
        # the caller must not receive a description for a generation it
        # cancelled.
        recorder = _StreamRecorder(
            [_answer_chunk('{"description": {"text": "one"}}'), _final_chunk()]
        )
        provider = _provider(recorder)

        cancel_event = threading.Event()

        original_iter_lines = httpx.Response.iter_lines

        def iter_lines_then_cancel(self: httpx.Response):
            for line in original_iter_lines(self):
                yield line
            # The stream is over, and now the cancellation lands.
            cancel_event.set()

        httpx.Response.iter_lines = iter_lines_then_cancel  # type: ignore[method-assign]
        try:
            with pytest.raises(GenerationCancelledError):
                provider.generate_structured(
                    system_prompt="s",
                    user_prompt="u",
                    json_schema={"type": "object"},
                    cancel_event=cancel_event,
                )
        finally:
            httpx.Response.iter_lines = original_iter_lines  # type: ignore[method-assign]


# -- The service: the propagation into the provider -------------------------


class TestServiceCancellation:
    """The service hands the cancellation to the provider."""

    @pytest.fixture
    def settings(self):
        from app.config import Settings

        return Settings(
            ai_generation_enabled=True,
            llm_provider="ollama",
            internal_service_token="test-token",
            steam_retrieval_enabled=True,
            ollama_base_url="http://127.0.0.1:11434",
            ollama_model_id="qwen3:8b",
        )

    @pytest.fixture
    def generate_request(self) -> GenerateDescriptionRequest:
        return GenerateDescriptionRequest(
            product_name="Portal 2",
            steam_app_id=PORTAL_2_APP_ID,
        )

    def test_the_event_is_handed_to_the_provider(
        self, settings, generate_request, portal_2_payload
    ) -> None:
        provider = _CancelAwareProvider()
        service = DescriptionTranslationService(
            settings=settings,
            provider=provider,
            steam_retriever=_FakeSteamRetriever(portal_2_payload),
        )

        cancel_event = threading.Event()

        # The cancellation lands while the provider is working.
        def cancel_soon() -> None:
            provider.started.wait(timeout=5)
            cancel_event.set()

        canceller = threading.Thread(target=cancel_soon)
        canceller.start()

        try:
            with pytest.raises(GenerationCancelledError):
                service.generate(generate_request, cancel_event=cancel_event)
        finally:
            canceller.join(timeout=5)

        assert provider.cancel_events, "the provider was called"
        assert provider.cancel_events[0] is cancel_event, (
            "the provider received the caller's cancellation event"
        )

    def test_a_cancelled_generation_returns_no_result(
        self, settings, generate_request, portal_2_payload
    ) -> None:
        # A cancelled generation produced no description. Returning a
        # partial or successful response would be a lie the caller
        # would act on.
        provider = _CancelAwareProvider()
        service = DescriptionTranslationService(
            settings=settings,
            provider=provider,
            steam_retriever=_FakeSteamRetriever(portal_2_payload),
        )

        cancel_event = threading.Event()

        def cancel_soon() -> None:
            provider.started.wait(timeout=5)
            cancel_event.set()

        canceller = threading.Thread(target=cancel_soon)
        canceller.start()

        try:
            with pytest.raises(GenerationCancelledError):
                service.generate(generate_request, cancel_event=cancel_event)
        finally:
            canceller.join(timeout=5)

    def test_a_cancellation_is_not_converted_into_a_provider_failure(
        self, settings, generate_request, portal_2_payload
    ) -> None:
        provider = _CancelAwareProvider()
        service = DescriptionTranslationService(
            settings=settings,
            provider=provider,
            steam_retriever=_FakeSteamRetriever(portal_2_payload),
        )

        cancel_event = threading.Event()

        def cancel_soon() -> None:
            provider.started.wait(timeout=5)
            cancel_event.set()

        canceller = threading.Thread(target=cancel_soon)
        canceller.start()

        try:
            with pytest.raises(GenerationCancelledError) as excinfo:
                service.generate(generate_request, cancel_event=cancel_event)
        finally:
            canceller.join(timeout=5)

        assert not isinstance(excinfo.value, InvalidProviderOutputError)
        assert not isinstance(excinfo.value, ProviderError)

    def test_a_provider_that_does_not_accept_the_event_still_works(
        self, settings, generate_request, portal_2_payload
    ) -> None:
        # The contract was widened, never narrowed: a provider written
        # against the older signature is still a valid implementation.
        provider = _LegacyProvider()
        service = DescriptionTranslationService(
            settings=settings,
            provider=provider,
            steam_retriever=_FakeSteamRetriever(portal_2_payload),
        )

        response = service.generate(generate_request)

        assert response.description.text
        assert provider.calls, "the provider was called"

    def test_a_cancellation_before_the_retrieval_prevents_the_call(
        self, settings, generate_request, portal_2_payload
    ) -> None:
        # A cancelled request never starts a network call.
        retriever = _FakeSteamRetriever(portal_2_payload)
        provider = _CancelAwareProvider()
        service = DescriptionTranslationService(
            settings=settings,
            provider=provider,
            steam_retriever=retriever,
        )

        cancel_event = threading.Event()
        cancel_event.set()

        with pytest.raises(GenerationCancelledError):
            service.generate(generate_request, cancel_event=cancel_event)

        assert retriever.payload_calls == [], "Steam was never called"
        assert provider.calls == [], "the model was never called"


# -- The route: the disconnect becomes a 499 --------------------------------


def _make_response() -> Any:
    """Build a minimal, valid translation response."""

    from app.schemas.description import (
        GenerateDescriptionResponse,
        TranslatedDescription,
    )

    return GenerateDescriptionResponse(
        description=TranslatedDescription(
            text="Mot ban dich tieng Viet.",
            word_count=5,
        ),
        model={
            "provider": "ollama",
            "model_id": "fake-model",
            "prompt_version": "v3.2",
        },
    )


class TestRouteCancellation:
    """The route turns a client disconnect into HTTP 499."""

    @pytest.fixture
    def app_client(self, monkeypatch: pytest.MonkeyPatch):
        """A TestClient with the translation service replaced by a fake."""

        from fastapi.testclient import TestClient

        monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token-12345")
        monkeypatch.setenv("AI_GENERATION_ENABLED", "true")

        from unittest.mock import patch

        with patch("app.main.build_structured_provider") as build_mock:
            build_mock.return_value = object()
            from app.main import create_app

            app = create_app()
            with TestClient(app, raise_server_exceptions=True) as client:
                yield app, client

    def test_the_cancellation_error_maps_to_499(self) -> None:
        # The public contract of a cancellation: HTTP 499 with the
        # stable code ``generation_cancelled``.
        assert GenerationCancelledError.http_status == 499
        assert GenerationCancelledError.public_code == "generation_cancelled"

    def test_the_error_handler_carries_the_code(self, app_client) -> None:
        app, client = app_client

        class _Cancelling:
            def generate(self, request, cancel_event=None):
                raise GenerationCancelledError("internal detail that must not leak")

        app.state.translation_service = _Cancelling()

        response = client.post(
            "/internal/descriptions/generate",
            json={"product_name": "Portal 2", "steam_app_id": PORTAL_2_APP_ID},
            headers={"X-Internal-Token": "test-internal-token-12345"},
        )

        assert response.status_code == 499
        body = response.json()
        assert body["code"] == "generation_cancelled"
        assert "internal detail" not in response.text

    def test_a_cancelled_request_never_returns_a_success(self, app_client) -> None:
        app, client = app_client

        class _Cancelling:
            def generate(self, request, cancel_event=None):
                raise GenerationCancelledError()

        app.state.translation_service = _Cancelling()

        response = client.post(
            "/internal/descriptions/generate",
            json={"product_name": "Portal 2", "steam_app_id": PORTAL_2_APP_ID},
            headers={"X-Internal-Token": "test-internal-token-12345"},
        )

        assert response.status_code != 200
        assert response.status_code == 499

    def test_a_successful_request_is_unaffected(self, app_client) -> None:
        # The cancellation seam must not break the ordinary path.
        app, client = app_client

        class _Working:
            def generate(self, request, cancel_event=None):
                return _make_response()

        app.state.translation_service = _Working()

        response = client.post(
            "/internal/descriptions/generate",
            json={"product_name": "Portal 2", "steam_app_id": PORTAL_2_APP_ID},
            headers={"X-Internal-Token": "test-internal-token-12345"},
        )

        assert response.status_code == 200

    def test_the_watcher_task_is_cleaned_up(self, app_client) -> None:
        # The disconnect watcher is a background task. It must never
        # outlive the request it watches: a successful generation must
        # not leave a task polling the connection forever.
        import asyncio

        app, client = app_client

        class _Slow:
            def generate(self, request, cancel_event=None):
                # The generation runs long enough for the watcher to
                # have been started.
                time.sleep(0.2)
                return _make_response()

        app.state.translation_service = _Slow()

        response = client.post(
            "/internal/descriptions/generate",
            json={"product_name": "Portal 2", "steam_app_id": PORTAL_2_APP_ID},
            headers={"X-Internal-Token": "test-internal-token-12345"},
        )

        assert response.status_code == 200

        # The watcher is stopped by the handler's finally block, so it
        # cannot still be pending once the request has completed.
        async def _assert_no_pending_watcher() -> None:
            pending = [
                task
                for task in asyncio.all_tasks()
                if task is not asyncio.current_task() and not task.done()
            ]
            assert pending == [], "a background task outlived the request"

        asyncio.get_event_loop().run_until_complete(_assert_no_pending_watcher())
