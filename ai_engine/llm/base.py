"""Provider-independent interfaces and errors for chat language models."""

from dataclasses import dataclass
from typing import Protocol


class LLMProviderError(RuntimeError):
    """Raised when a configured LLM provider cannot complete a request."""


class LLMConfigurationError(ValueError):
    """Raised when provider settings are incomplete or unsafe."""


@dataclass(frozen=True)
class ProviderHealth:
    """Explicit provider availability result."""

    available: bool
    detail: str


class LLMProvider(Protocol):
    """Interface implemented by local and hosted text generation providers."""

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...

    def health_check(self) -> ProviderHealth: ...

    def close(self) -> None: ...
