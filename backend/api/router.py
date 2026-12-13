"""Versioned application API router."""

from fastapi import APIRouter, Depends

from backend.api.routes.analytics import router as analytics_router
from backend.api.routes.assistant import router as assistant_router
from backend.api.routes.conversations import router as conversations_router
from backend.api.routes.customers import router as customers_router
from backend.api.routes.documents import router as documents_router
from backend.api.routes.evaluation import router as evaluation_router
from backend.api.routes.health import router as health_router
from backend.api.routes.replies import router as replies_router
from backend.api.routes.settings import router as settings_router
from backend.api.routes.tickets import router as tickets_router
from backend.dependencies.auth import require_api_access_token

api_router = APIRouter()
api_router.include_router(health_router)

protected_router = APIRouter(dependencies=[Depends(require_api_access_token)])
protected_router.include_router(customers_router)
protected_router.include_router(tickets_router)
protected_router.include_router(conversations_router)
protected_router.include_router(analytics_router)
protected_router.include_router(assistant_router)
protected_router.include_router(documents_router)
protected_router.include_router(replies_router)
protected_router.include_router(evaluation_router)
protected_router.include_router(settings_router)
api_router.include_router(protected_router)
