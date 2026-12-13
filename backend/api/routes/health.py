"""Application health endpoints."""

import logging

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from backend.config import get_settings
from backend.dependencies.runtime import get_database_engine
from backend.schemas.application import HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    database_engine: Engine = Depends(get_database_engine),
) -> HealthResponse:
    """Report app liveness and configured database connectivity."""

    try:
        with database_engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError:
        logger.exception("Database health check failed.")
        return HealthResponse(
            status="degraded",
            database="unavailable",
            application=get_settings().app_name,
        )
    return HealthResponse(
        status="ok",
        database="ok",
        application=get_settings().app_name,
    )
