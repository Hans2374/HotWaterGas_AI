"""Tests for the production API-documentation gate.

``/docs``, ``/redoc`` and ``/openapi.json`` are development aids. They are
disabled when ``APP_ENV=production`` and left untouched everywhere else.
The gate is ``APP_ENV`` itself, so there is no extra setting to keep in
sync.

The app is built per test with the environment already set, because
``create_app`` reads the settings when it constructs the FastAPI object.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

DOC_PATHS = ("/docs", "/redoc", "/openapi.json")


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch):
    """Build a ``TestClient`` for a given ``APP_ENV``.

    The client is entered as a context manager so the lifespan runs: the
    health and readiness routes read ``app.state.settings``, which the
    lifespan populates.
    """

    clients: list[TestClient] = []

    def _make(app_env: str) -> TestClient:
        monkeypatch.setenv("APP_ENV", app_env)
        client = TestClient(create_app())
        client.__enter__()
        clients.append(client)
        return client

    yield _make

    for client in clients:
        client.__exit__(None, None, None)


class TestDocumentationGate:
    @pytest.mark.parametrize("path", DOC_PATHS)
    def test_documentation_is_disabled_in_production(self, make_client, path: str) -> None:
        assert make_client("production").get(path).status_code == 404

    @pytest.mark.parametrize("path", DOC_PATHS)
    def test_documentation_is_available_in_development(self, make_client, path: str) -> None:
        assert make_client("development").get(path).status_code == 200

    @pytest.mark.parametrize("path", DOC_PATHS)
    def test_documentation_is_available_in_staging(self, make_client, path: str) -> None:
        # Only production is gated: staging is a non-production environment.
        assert make_client("staging").get(path).status_code == 200

    def test_the_internal_routes_still_exist_in_production(
        self, make_client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Disabling the docs must not disable the routes. With an internal
        # token configured, a request that presents none is rejected with
        # 401 by the auth dependency, which proves the route is mounted.
        monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-token-not-a-real-secret")
        response = make_client("production").post(
            "/internal/descriptions/generate",
            json={"product_name": "Portal 2", "steam_app_id": 620},
        )
        assert response.status_code == 401

    def test_health_and_readiness_stay_public_in_production(self, make_client) -> None:
        client = make_client("production")
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
