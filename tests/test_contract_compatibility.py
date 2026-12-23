"""Backend contract-compatibility tests.

The .NET backend calls ``POST /internal/descriptions/generate`` with the
``X-Internal-Token`` header and parses the response into its own DTOs. The
Groq migration changes the *upstream LLM*, not that contract, so these
tests pin the surface the backend depends on:

* the canonical path exists and the legacy alias still resolves;
* the request schema accepts exactly what the backend sends;
* the response schema exposes the fields the backend reads;
* the documented status codes are unchanged;
* authentication is still enforced with the internal token.

If any of these change, the backend must be updated in the same release -
which is exactly what these tests are here to prevent by accident.
"""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from app.main import create_app
from app.routers.descriptions import CANONICAL_PATH, LEGACY_PATH
from app.schemas.description import GenerateDescriptionResponse

TOKEN = "test-token-not-a-real-secret"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", TOKEN)
    with TestClient(create_app()) as test_client:
        yield test_client


class TestRouteContract:
    def test_the_canonical_path_is_unchanged(self) -> None:
        # The .NET client hardcodes this exact path.
        assert CANONICAL_PATH == "/generate"
        assert LEGACY_PATH == "/generate-v3"

    def test_the_canonical_route_is_registered(self, client: TestClient) -> None:
        # The registered routes are asserted through the published OpenAPI
        # document rather than through ``app.routes``: on current FastAPI a
        # mounted router appears as an internal container object with no
        # ``.path``, so filtering the route table for paths tests the
        # framework's internals instead of this application's contract.
        paths = client.app.openapi()["paths"]
        assert "/internal/descriptions/generate" in paths
        # The endpoint is a POST, and the path alone would still pass if
        # the method were changed or dropped.
        operations = paths["/internal/descriptions/generate"]
        assert "post" in operations

    def test_the_legacy_alias_is_still_routable(self, client: TestClient) -> None:
        # 401 (not 404) proves the route exists and only auth failed.
        response = client.post(
            "/internal/descriptions/generate-v3",
            json={"product_name": "Portal 2", "steam_app_id": 620},
        )
        assert response.status_code == 401

    def test_the_openapi_document_publishes_only_the_canonical_path(self) -> None:
        schema = generate_schema()
        paths = schema["paths"]
        assert "/internal/descriptions/generate" in paths
        assert "/internal/descriptions/generate-v3" not in paths


def generate_schema() -> dict:
    """The OpenAPI schema of a fresh app, built without the docs gate."""

    app = create_app()
    return app.openapi()


class TestAuthenticationContract:
    def test_a_missing_token_is_401(self, client: TestClient) -> None:
        response = client.post(
            "/internal/descriptions/generate",
            json={"product_name": "Portal 2", "steam_app_id": 620},
        )
        assert response.status_code == 401

    def test_an_invalid_token_is_401(self, client: TestClient) -> None:
        response = client.post(
            "/internal/descriptions/generate",
            json={"product_name": "Portal 2", "steam_app_id": 620},
            headers={"X-Internal-Token": "wrong"},
        )
        assert response.status_code == 401

    def test_the_header_name_is_unchanged(self) -> None:
        from app.dependencies.auth import HEADER_NAME

        assert HEADER_NAME == "X-Internal-Token"


class TestSchemaContract:
    def test_the_request_accepts_the_backend_payload(self) -> None:
        from app.schemas.description import GenerateDescriptionRequest

        request = GenerateDescriptionRequest(product_name="Portal 2", steam_app_id=620)
        assert request.product_name == "Portal 2"
        assert request.steam_app_id == 620

    def test_the_request_accepts_a_missing_app_id(self) -> None:
        from app.schemas.description import GenerateDescriptionRequest

        assert GenerateDescriptionRequest(product_name="Portal 2").steam_app_id is None

    def test_the_response_exposes_the_fields_the_backend_reads(self) -> None:
        # These are the members the .NET DTO deserialises.
        fields = set(GenerateDescriptionResponse.model_fields)
        for expected in ("description", "model", "warnings"):
            assert expected in fields, f"{expected} is read by the backend"

    def test_the_draft_schema_is_unchanged_in_shape(self) -> None:
        from app.schemas.description import DescriptionTranslationDraft

        schema = DescriptionTranslationDraft.model_json_schema()
        assert "description" in schema["properties"]

    def test_the_documented_status_codes_are_unchanged(self) -> None:
        schema = generate_schema()
        responses = schema["paths"]["/internal/descriptions/generate"]["post"]["responses"]
        for code in ("200", "401", "404", "409", "413", "422", "500", "502", "503", "504"):
            assert code in responses, f"{code} is part of the published contract"
