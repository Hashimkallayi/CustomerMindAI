"""Typed-enough HTTP client used by every Streamlit page."""

import os
from functools import lru_cache
from typing import Any

import httpx


class APIError(RuntimeError):
    """Safe message returned when the backend request cannot be completed."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class APIClient:
    """Small synchronous client for the local FastAPI application."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_token: str | None = None,
        timeout_seconds: float = 30,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("CUSTOMERMIND_API_URL", "http://127.0.0.1:8000/api")
        ).rstrip("/")
        token = (
            api_token
            or os.getenv("CUSTOMERMIND_API_TOKEN")
            or os.getenv("API_ACCESS_TOKEN")
        )
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(timeout=timeout_seconds)

    def get(self, path: str, *, params: dict[str, Any] | None = None) -> Any:
        """Perform a GET request against the configured API."""

        return self._request("GET", path, params=params)

    def post(
        self,
        path: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Perform a POST request."""

        return self._request("POST", path, json=json, params=params)

    def put(self, path: str, *, json: Any = None) -> Any:
        """Perform a PUT request."""

        return self._request("PUT", path, json=json)

    def patch(self, path: str, *, json: Any = None) -> Any:
        """Perform a PATCH request."""

        return self._request("PATCH", path, json=json)

    def delete(self, path: str) -> Any:
        """Perform a DELETE request."""

        return self._request("DELETE", path)

    def upload(
        self,
        path: str,
        filename: str,
        content: bytes,
        content_type: str,
    ) -> Any:
        """Upload one file as multipart form data."""

        return self._request(
            "POST",
            path,
            files={"file": (filename, content, content_type)},
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""

        self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> Any:
        """Perform a request and normalize expected transport/API errors."""

        try:
            response = self._client.request(
                method,
                f"{self.base_url}/{path.lstrip('/')}",
                headers=self._headers,
                **kwargs,
            )
        except httpx.TimeoutException as error:
            raise APIError("The backend request timed out.") from error
        except httpx.RequestError as error:
            raise APIError(
                f"Cannot reach the CustomerMind AI backend at {self.base_url}."
            ) from error

        if response.is_error:
            message = response.reason_phrase or "The backend rejected the request."
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, dict):
                error_data = body.get("error")
                if isinstance(error_data, dict) and isinstance(
                    error_data.get("message"), str
                ):
                    message = error_data["message"]
                elif isinstance(body.get("detail"), str):
                    message = body["detail"]
            raise APIError(message, status_code=response.status_code)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()


@lru_cache(maxsize=2)
def get_api_client(base_url: str | None = None) -> APIClient:
    """Reuse the HTTP connection pool across Streamlit reruns."""

    return APIClient(base_url)
