"""Groq Cloud chat provider with secret-safe configuration."""

from groq import APIError, Groq

from ai_engine.llm.base import (
    LLMConfigurationError,
    LLMProviderError,
    ProviderHealth,
)


class GroqLLMProvider:
    """Chat completion client backed by the official Groq Python SDK."""

    def __init__(
        self,
        api_key: str | None,
        model: str,
        *,
        timeout_seconds: int = 30,
        client: Groq | None = None,
    ) -> None:
        if client is None and not api_key:
            raise LLMConfigurationError("GROQ_API_KEY is required for Groq.")
        if not model.strip():
            raise LLMConfigurationError("GROQ_MODEL cannot be empty.")
        if timeout_seconds < 1:
            raise LLMConfigurationError("Groq timeout must be positive.")

        self.model = model
        try:
            self._client = client or Groq(
                api_key=api_key,
                timeout=timeout_seconds,
            )
        except Exception as error:
            raise LLMConfigurationError(
                "Could not initialize the Groq client."
            ) from error

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate one chat completion from the Groq API."""

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=1200,
            )
        except APIError as error:
            raise LLMProviderError("Groq completion request failed.") from error

        if not response.choices or not response.choices[0].message.content:
            raise LLMProviderError("Groq returned an empty completion.")
        return response.choices[0].message.content.strip()

    def health_check(self) -> ProviderHealth:
        """Check API/key access by requesting the configured model list."""

        try:
            response = self._client.models.list()
        except APIError:
            return ProviderHealth(
                False, "Groq API is unavailable or credentials are invalid."
            )
        available_models = {
            model.id for model in response.data if isinstance(model.id, str)
        }
        if self.model not in available_models:
            return ProviderHealth(
                False,
                f"Configured Groq model {self.model!r} is not available.",
            )
        return ProviderHealth(True, "Groq API is reachable.")

    def close(self) -> None:
        """Close the SDK HTTP client and release its connection pool."""

        self._client.close()
