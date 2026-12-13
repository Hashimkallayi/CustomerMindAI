"""Streamlit shell and page smoke tests when the backend is unavailable."""

from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from frontend.api_client import APIClient, APIError
from frontend.views import (
    analytics,
    assistant,
    evaluation,
    knowledge_base,
    overview,
    reply_generator,
    settings,
    ticket_intelligence,
    tickets,
)

_APP_PATH = Path(__file__).resolve().parents[2] / "frontend" / "app.py"
_EXPECTED_PAGES = (
    "Overview",
    "AI Support Assistant",
    "Ticket Management",
    "Ticket Intelligence",
    "Business Analytics",
    "Knowledge Base",
    "AI Reply Generator",
    "RAG Evaluation Lab",
    "Settings",
)


class _UnavailableAPIClient:
    """Raise expected transport errors so every page exercises its fallback."""

    @staticmethod
    def _unavailable(*_args, **_kwargs):
        raise APIError("Test backend is unavailable.")

    get = _unavailable
    post = _unavailable
    put = _unavailable
    patch = _unavailable
    delete = _unavailable
    upload = _unavailable


def test_all_nine_pages_render_and_handle_backend_unavailability(monkeypatch) -> None:
    """Verify navigation and explicit API-error states without network services."""

    unavailable_client = _UnavailableAPIClient()
    for module in (
        analytics,
        assistant,
        evaluation,
        knowledge_base,
        overview,
        reply_generator,
        settings,
        ticket_intelligence,
        tickets,
    ):
        monkeypatch.setattr(
            module,
            "get_api_client",
            lambda: unavailable_client,
        )

    app = AppTest.from_file(str(_APP_PATH), default_timeout=20).run()
    assert not app.exception
    assert tuple(app.radio[0].options) == _EXPECTED_PAGES
    assert app.error

    for page_name in _EXPECTED_PAGES:
        app.radio[0].set_value(page_name).run()
        assert not app.exception, (page_name, app.exception)
        assert app.title[0].value == page_name
        assert app.error


def test_api_client_sends_configured_bearer_token() -> None:
    """Keep the backend credential server-side and attach it to API requests."""

    token = "local-api-access-token-used-in-test"
    client = APIClient("http://backend.test/api", api_token=token)
    observed_authorization = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        observed_authorization.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"status": "ok"})

    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handle_request))
    try:
        assert client.get("/health") == {"status": "ok"}
    finally:
        client.close()

    assert observed_authorization == [f"Bearer {token}"]
