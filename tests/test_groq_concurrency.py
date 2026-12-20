"""Concurrency-limit tests for the GroqCloud provider.

The limit is a per-process bounded semaphore, because generation runs in a
worker thread (``asyncio.to_thread``) rather than on the event loop. These
tests pin three things: an excess request is refused with the *existing*
rate-limit semantics, the permit is always released, and the limit is
configurable.

No real request is made: every call goes through ``httpx.MockTransport``.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional

import httpx
import pytest

from app.errors import ProviderRateLimitError
from app.providers.groq import GroqProvider, ProviderRateLimitExceededByCapacity

API_KEY = "test-key-not-a-real-credential"
MODEL_ID = "test/model-a"


def _ok_body(payload: Dict[str, Any]) -> bytes:
    line = json.dumps(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": json.dumps(payload)},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    return f"data: {line}\n\ndata: [DONE]\n\n".encode("utf-8")


def _provider(
    handler: Any,
    *,
    max_concurrency: int = 2,
    semaphore: Optional[threading.BoundedSemaphore] = None,
) -> GroqProvider:
    return GroqProvider(
        api_key=API_KEY,
        model_id=MODEL_ID,
        request_timeout_seconds=30,
        max_concurrency=max_concurrency,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        semaphore=semaphore,
    )


def _generate(provider: GroqProvider) -> Dict[str, Any]:
    return provider.generate_structured(
        system_prompt="s",
        user_prompt="u",
        json_schema={"type": "object"},
    )


class TestConcurrencyLimit:
    def test_an_excess_request_is_refused_with_the_rate_limit_error(self) -> None:
        # A semaphore held elsewhere simulates one generation in flight
        # while the limit is one.
        semaphore = threading.BoundedSemaphore(1)
        assert semaphore.acquire(blocking=False)

        provider = _provider(
            lambda r: httpx.Response(200, content=_ok_body({"a": 1})),
            semaphore=semaphore,
        )

        with pytest.raises(ProviderRateLimitError) as excinfo:
            _generate(provider)

        # The capacity refusal is a *subclass* of the existing rate-limit
        # error, so the public contract (429 / rate_limited) is unchanged.
        assert isinstance(excinfo.value, ProviderRateLimitExceededByCapacity)
        assert excinfo.value.http_status == 429
        assert excinfo.value.public_code == "rate_limited"

        semaphore.release()

    def test_the_permit_is_released_after_success(self) -> None:
        semaphore = threading.BoundedSemaphore(1)
        provider = _provider(
            lambda r: httpx.Response(200, content=_ok_body({"a": 1})),
            semaphore=semaphore,
        )

        _generate(provider)
        # If the permit leaked, this second call would be refused.
        _generate(provider)
        assert semaphore.acquire(blocking=False)
        semaphore.release()

    def test_the_permit_is_released_after_a_provider_error(self) -> None:
        semaphore = threading.BoundedSemaphore(1)
        provider = _provider(lambda r: httpx.Response(500, json={"e": 1}), semaphore=semaphore)

        with pytest.raises(Exception):
            _generate(provider)

        assert semaphore.acquire(blocking=False), "the permit must not leak on failure"
        semaphore.release()

    def test_the_permit_is_released_after_a_cancellation(self) -> None:
        semaphore = threading.BoundedSemaphore(1)
        provider = _provider(
            lambda r: httpx.Response(200, content=_ok_body({"a": 1})),
            semaphore=semaphore,
        )
        event = threading.Event()
        event.set()

        with pytest.raises(Exception):
            provider.generate_structured(
                system_prompt="s",
                user_prompt="u",
                json_schema={"type": "object"},
                cancel_event=event,
            )

        assert semaphore.acquire(blocking=False), "the permit must not leak on cancellation"
        semaphore.release()

    def test_only_the_configured_number_of_calls_run_at_once(self) -> None:
        # A real two-thread race with a limit of one: the second caller
        # must be refused while the first holds the permit.
        semaphore = threading.BoundedSemaphore(1)
        entered = threading.Event()
        release = threading.Event()
        outcomes: List[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            entered.set()
            release.wait(5)
            return httpx.Response(200, content=_ok_body({"a": 1}))

        provider = _provider(handler, semaphore=semaphore)

        def first() -> None:
            try:
                _generate(provider)
                outcomes.append("first-ok")
            except Exception:  # noqa: BLE001
                outcomes.append("first-failed")

        thread = threading.Thread(target=first)
        thread.start()
        assert entered.wait(5), "the first call must reach the handler"

        try:
            _generate(provider)
            outcomes.append("second-ok")
        except ProviderRateLimitError:
            outcomes.append("second-refused")
        finally:
            release.set()
            thread.join(10)

        assert "second-refused" in outcomes
        assert "first-ok" in outcomes

    def test_the_limit_is_configurable(self) -> None:
        from app.config import Settings

        assert Settings().groq_max_concurrency == 2
        assert Settings(groq_max_concurrency=5).groq_max_concurrency == 5

    def test_two_permits_allow_two_calls_and_refuse_the_third(self) -> None:
        # The default is 2, so saturation at 2 (not 1) is the real case.
        semaphore = threading.BoundedSemaphore(2)
        provider = _provider(
            lambda r: httpx.Response(200, content=_ok_body({"a": 1})),
            semaphore=semaphore,
        )

        assert semaphore.acquire(blocking=False)
        assert semaphore.acquire(blocking=False)
        try:
            with pytest.raises(ProviderRateLimitError):
                _generate(provider)
        finally:
            semaphore.release()
            semaphore.release()

        # Both permits are free again, so a call succeeds.
        _generate(provider)

    def test_a_cancellation_before_the_request_does_not_release_a_permit(self) -> None:
        # The permit is acquired only after the pre-request cancellation
        # check, so a cancelled call must leave the semaphore untouched.
        # A bounded semaphore raises on an over-release, which would fail
        # here if the finally block released a permit never taken.
        from app.errors import GenerationCancelledError

        semaphore = threading.BoundedSemaphore(1)
        provider = _provider(
            lambda r: httpx.Response(200, content=_ok_body({"a": 1})),
            semaphore=semaphore,
        )
        event = threading.Event()
        event.set()

        with pytest.raises(GenerationCancelledError):
            provider.generate_structured(
                system_prompt="s",
                user_prompt="u",
                json_schema={"type": "object"},
                cancel_event=event,
            )

        # The single permit is still free and exactly one release is possible.
        assert semaphore.acquire(blocking=False)
        semaphore.release()

    def test_an_invalid_limit_is_rejected(self) -> None:
        from pydantic import ValidationError

        from app.config import Settings

        for bad in (0, -1, 33):
            with pytest.raises(ValidationError):
                Settings(groq_max_concurrency=bad)
