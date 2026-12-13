"""Settings-driven LLM provider construction."""

import ipaddress
from urllib.parse import urlparse

from ai_engine.llm.base import LLMConfigurationError, LLMProvider
from ai_engine.llm.groq_provider import GroqLLMProvider
from ai_engine.llm.ollama_provider import OllamaLLMProvider
from backend.config import Settings, get_settings


def create_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Create the configured provider without silently switching providers."""

    configuration = settings or get_settings()
    if configuration.llm_provider == "groq":
        api_key = (
            configuration.groq_api_key.get_secret_value()
            if configuration.groq_api_key
            else None
        )
        return GroqLLMProvider(
            api_key=api_key,
            model=configuration.groq_model,
            timeout_seconds=configuration.groq_timeout_seconds,
        )

    parsed_url = urlparse(configuration.ollama_base_url)
    environment = configuration.app_env.lower()
    hostname = parsed_url.hostname
    uses_loopback = hostname is not None and (
        hostname == "localhost" or hostname.endswith(".localhost")
    )
    if hostname is not None:
        try:
            uses_loopback = uses_loopback or ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            pass

    if environment not in {"development", "dev", "test", "local"} and uses_loopback:
        raise LLMConfigurationError(
            "Cloud environments require an explicitly reachable Ollama URL; "
            "localhost is not a cloud provider."
        )
    return OllamaLLMProvider(
        base_url=configuration.ollama_base_url,
        model=configuration.ollama_model,
        timeout_seconds=configuration.ollama_timeout_seconds,
    )
