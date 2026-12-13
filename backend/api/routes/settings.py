"""Safe runtime settings and provider connection diagnostics."""

from fastapi import APIRouter, Depends, HTTPException

from ai_engine.llm.base import LLMConfigurationError
from ai_engine.llm.factory import create_llm_provider
from backend.dependencies.runtime import ApplicationRuntime, get_runtime
from backend.schemas.application import (
    ProviderStatusResponse,
    SettingsResponse,
    SettingsUpdate,
)

router = APIRouter(prefix="/settings", tags=["settings"])


def _settings_response(runtime: ApplicationRuntime) -> SettingsResponse:
    """Expose operational settings while never serializing secret values."""

    settings = runtime.settings
    return SettingsResponse(
        llm_provider=settings.llm_provider,
        groq_model=settings.groq_model,
        ollama_model=settings.ollama_model,
        ollama_base_url=settings.ollama_base_url,
        groq_api_key_configured=bool(
            settings.groq_api_key and settings.groq_api_key.get_secret_value().strip()
        ),
        top_k=settings.top_k,
        min_dense_score=settings.min_dense_score,
        rrf_constant=settings.rrf_constant,
        max_context_chars=settings.max_context_chars,
    )


@router.get("", response_model=SettingsResponse)
def get_application_settings(
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> SettingsResponse:
    """Return safe current settings; never return API keys."""

    return _settings_response(runtime)


@router.put("", response_model=SettingsResponse)
def update_application_settings(
    payload: SettingsUpdate,
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> SettingsResponse:
    """Validate and apply provider, model, and retrieval settings in memory."""

    try:
        runtime.update_settings(payload.model_dump(exclude_unset=True))
    except LLMConfigurationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(
            status_code=422, detail="Settings validation failed."
        ) from error
    return _settings_response(runtime)


@router.post("/test-provider", response_model=ProviderStatusResponse)
def test_provider_connection(
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> ProviderStatusResponse:
    """Test the currently selected provider without exposing credentials."""

    provider = None
    try:
        provider = create_llm_provider(runtime.settings)
        health = provider.health_check()
        return ProviderStatusResponse(
            provider=runtime.settings.llm_provider,
            available=health.available,
            detail=health.detail,
        )
    except LLMConfigurationError as error:
        return ProviderStatusResponse(
            provider=runtime.settings.llm_provider,
            available=False,
            detail=str(error),
        )
    finally:
        if provider is not None:
            provider.close()
