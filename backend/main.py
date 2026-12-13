"""FastAPI application factory and OpenAPI entry point."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from ai_engine.rag.factory import RAGServices, create_rag_services
from backend.api.router import api_router
from backend.config import Settings, get_settings
from backend.dependencies.runtime import ApplicationRuntime
from database.connection import SessionLocal, engine
from database.init_db import initialize_database

logger = logging.getLogger(__name__)


def create_app(
    *,
    settings: Settings | None = None,
    database_engine: Engine = engine,
    database_session_factory: sessionmaker[Session] = SessionLocal,
    rag_factory: Callable[[Settings], RAGServices] = create_rag_services,
) -> FastAPI:
    """Build the application with injectable database and AI dependencies."""

    configuration = settings or get_settings()
    runtime = ApplicationRuntime(configuration, rag_factory)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        initialize_database(application.state.database_engine)
        try:
            yield
        finally:
            runtime.close()

    application = FastAPI(
        title=configuration.app_name,
        description=(
            "Customer support intelligence, grounded AI assistance, and "
            "database-backed business analytics."
        ),
        version="1.0.0",
        lifespan=lifespan,
        debug=configuration.debug,
    )
    application.state.runtime = runtime
    application.state.database_engine = database_engine
    application.state.session_factory = database_session_factory
    application.include_router(api_router, prefix="/api")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @application.exception_handler(HTTPException)
    async def handle_http_error(
        request: Request,
        exception: HTTPException,
    ) -> JSONResponse:
        detail = (
            exception.detail
            if isinstance(exception.detail, str)
            else "The request could not be completed."
        )
        return JSONResponse(
            status_code=exception.status_code,
            content={
                "error": {
                    "code": f"http_{exception.status_code}",
                    "message": detail,
                }
            },
            headers=exception.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exception: RequestValidationError,
    ) -> JSONResponse:
        errors = [
            {
                "field": ".".join(str(part) for part in error["loc"]),
                "message": error["msg"],
            }
            for error in exception.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "One or more request fields are invalid.",
                    "details": errors,
                }
            },
        )

    return application


app = create_app()
