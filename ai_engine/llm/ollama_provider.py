"""Ollama local/remote chat provider using its documented HTTP API."""

from urllib.parse import urlparse

import httpx

from ai_engine.llm.base import (
    LLMConfigurationError,
    LLMProviderError,
    ProviderHealth,
)


class OllamaLLMProvider:
    """Chat completion client for an explicitly configured Ollama endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout_seconds: int = 120,
        client: httpx.Client | None = None,
    ) -> None:
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise LLMConfigurationError("Ollama base URL must be an HTTP(S) URL.")
        if not model.strip():
            raise LLMConfigurationError("Ollama model name cannot be empty.")
        if timeout_seconds < 1:
            raise LLMConfigurationError("Ollama timeout must be positive.")

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._owns_client = client is None

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate one non-streaming response from the Ollama chat endpoint."""

        try:
            response = self._client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            content = payload.get("message", {}).get("content")
        except httpx.HTTPError as error:
            raise LLMProviderError("Ollama request failed.") from error
        except (ValueError, AttributeError) as error:
            raise LLMProviderError("Ollama returned an invalid response.") from error

        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError("Ollama response did not contain message text.")
        return content.strip()

    def health_check(self) -> ProviderHealth:
        """Check server reachability and availability of the configured model."""

        try:
            response = self._client.get(
                f"{self.base_url}/api/tags",
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError:
            return ProviderHealth(False, "Ollama server is unavailable.")
        except ValueError:
            return ProviderHealth(False, "Ollama returned an invalid model list.")

        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return ProviderHealth(False, "Ollama returned an invalid model list.")
        installed_names = {
            model.get("name")
            for model in models
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        }
        if ":" in self.model:
            model_available = self.model in installed_names
        else:
            model_available = any(
                name.split(":", maxsplit=1)[0] == self.model for name in installed_names
            )
        if not model_available:
            return ProviderHealth(
                False,
                f"Configured Ollama model {self.model!r} is not installed.",
            )
        return ProviderHealth(True, "Ollama server and configured model are available.")

    def close(self) -> None:
        """Close the HTTP client when this provider created it."""

        if self._owns_client:
            self._client.close()
