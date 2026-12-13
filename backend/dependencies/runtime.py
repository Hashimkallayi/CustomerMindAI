"""Process-scoped AI services and request database dependencies."""

from collections.abc import Callable, Generator
from threading import RLock

from fastapi import Request
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from ai_engine.llm.factory import create_llm_provider
from ai_engine.rag.factory import RAGServices, create_rag_services
from ai_engine.rag.pipeline import RAGPipeline
from backend.config import Settings


class ApplicationRuntime:
    """Lazily build reusable AI resources and safely apply validated settings."""

    def __init__(
        self,
        settings: Settings,
        rag_factory: Callable[[Settings], RAGServices] = create_rag_services,
    ) -> None:
        self.settings = settings
        self._rag_factory = rag_factory
        self._rag_services: RAGServices | None = None
        self._lock = RLock()

    def rag_services(self) -> RAGServices:
        """Return the shared RAG stack, creating it only when first required."""

        with self._lock:
            if self._rag_services is None:
                self._rag_services = self._rag_factory(self.settings)
            return self._rag_services

    def update_settings(self, updates: dict[str, object]) -> Settings:
        """Validate safe runtime changes and rebind provider/retrieval settings."""

        with self._lock:
            values = self.settings.model_dump(mode="python")
            values.update(updates)
            candidate = Settings(_env_file=None, **values)
            provider_configuration_changed = any(
                getattr(candidate, name) != getattr(self.settings, name)
                for name in (
                    "llm_provider",
                    "groq_model",
                    "ollama_model",
                    "ollama_base_url",
                )
            )
            new_provider = (
                create_llm_provider(candidate)
                if provider_configuration_changed
                else None
            )
            services = self._rag_services
            if services is not None:
                services.retriever.settings = candidate
                services.pipeline.max_context_chars = candidate.max_context_chars
                if new_provider is not None:
                    old_provider = services.llm_provider
                    services.llm_provider = new_provider
                    services.pipeline = RAGPipeline(
                        services.retriever,
                        new_provider,
                        max_context_chars=candidate.max_context_chars,
                    )
                    old_provider.close()
            elif new_provider is not None:
                new_provider.close()
            self.settings = candidate
            return candidate

    def close(self) -> None:
        """Release shared RAG resources during application shutdown."""

        with self._lock:
            if self._rag_services is not None:
                self._rag_services.close()
                self._rag_services = None


def get_runtime(request: Request) -> ApplicationRuntime:
    """Resolve process-scoped services from the current FastAPI application."""

    return request.app.state.runtime


def get_db(request: Request) -> Generator[Session, None, None]:
    """Provide one request-scoped database session with rollback on error."""

    factory: sessionmaker[Session] = request.app.state.session_factory
    session = factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_database_engine(request: Request) -> Engine:
    """Resolve the configured engine for health checks and migrations."""

    return request.app.state.database_engine
